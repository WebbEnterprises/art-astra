"""Exercise HTTP and trainer-thread control with a deterministic fake trainer."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import studio


OPTIONS = dict(threads=4, batch=14, max_sites=5, streak=2)


class TestStudio(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        home = Path(folder.name)
        self.out = home / 'runs'
        self.model, self.lesson = home / 'model', home / 'lesson.json'
        self.title = 'Topic </script><script>alert("x")</script> ☀'
        self.lesson.write_text(json.dumps(dict(title=self.title)))
        (home / 'studio.html').write_text('<script>const data=__ASTRA_DATA__</script>')
        (home / 'ART-Astra-v2.html').write_text('Demo')
        self.gate = threading.Event()
        self.ready = threading.Event()
        self.server = studio.create_server(self.model, self.lesson, self.out, port=0,
                                           root=home, trainer=self.train)
        self.port = self.server.server_port
        self.host = f'127.0.0.1:{self.port}'
        self.thread = threading.Thread(target=self.server.serve_forever, args=(.01,), daemon=True)
        self.thread.start()
        self.addCleanup(self.close)

    def train(self, model, lesson, emit, **kwargs):
        self.assertEqual((model, lesson), (str(self.model), str(self.lesson)))
        self.assertEqual(kwargs, OPTIONS)
        e = {'step': 1}
        emit(e)
        e['step'] = 2
        self.ready.set()
        if not self.gate.wait(4):
            raise RuntimeError('Test timeout')
        emit(e)
        return dict(events=[dict(step=1), e], passed=True)

    def close(self):
        self.gate.set()
        self.server.shutdown()
        self.server.job.close()
        self.thread.join(2)
        self.server.server_close()

    def request(self, path, body=None, **extra):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=3)
        try:
            headers = {}
            if body is not None:
                headers.update({'Origin': 'http://' + self.host, 'Content-Type': 'application/json',
                                'X-Astra-Token': self.server.token})
            headers.update(extra)
            conn.request('GET' if body is None else 'POST', path,
                         body=None if body is None else json.dumps(body), headers=headers)
            response = conn.getresponse()
            payload = response.read().decode()
            if 'application/json' in response.getheader('Content-Type', ''):
                payload = json.loads(payload)
            return response.status, payload
        finally:
            conn.close()

    def until(self, status):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            code, data = self.request('/api/state')
            self.assertEqual(code, 200)
            if data['status'] == status:
                return data
            time.sleep(.01)
        self.fail(f'Expected {status}, got {data}')

    def test_origin_token_and_page(self):
        _, page = self.request('/')
        self.assertEqual(page.count('</script>'), 1)
        cfg = json.loads(page.split('=', 1)[1].removesuffix('</script>'))
        self.assertEqual(cfg, dict(mode='live', title=self.title, threads=4, token=self.server.token,
                                   can_share=self.server.can_share))
        self.assertEqual(self.request('/demo'), (200, 'Demo'))
        self.assertEqual(self.request('/lesson.json')[0], 404)
        self.assertEqual(self.request('/api/state', Host='other.invalid')[0], 403)
        self.assertEqual(self.request('/api/start', OPTIONS, Origin='http://other.invalid')[0], 403)
        self.assertEqual(self.request('/api/start', OPTIONS, **{'X-Astra-Token': 'wrong'})[0], 403)
        self.assertEqual(self.until('idle')['elapsed'], 0)

    def test_inline_map_keeps_lesson_data_separate(self):
        with tempfile.TemporaryDirectory() as loc:
            root = Path(loc)
            (root / 'studio.html').write_text(
                '<style>/*__ASTRA_WEIGHT_CSS__*/</style><script>/*__ASTRA_WEIGHT_JS__*/</script>'
                '<script>const data=__ASTRA_DATA__</script>')
            (root / 'weight-map.css').write_text('.map{}')
            (root / 'weight-map.js').write_text('window.AstraWeightMap={};')
            title = self.title + '/*__ASTRA_WEIGHT_JS__*/'
            page = studio._render_studio(root, dict(title=title))
            self.assertIn('<style>.map{}</style>', page)
            self.assertEqual(page.count('window.AstraWeightMap={}'), 1)
            self.assertEqual(page.count('</script>'), 2)
            self.assertEqual(json.loads(page.split('const data=')[1].removesuffix('</script>'))['title'],title)
            (root / 'weight-map.js').write_text('</script>')
            with self.assertRaises(ValueError):
                studio._render_studio(root, {})

    def test_validate(self):
        for change in [dict(threads=True), dict(threads=65), dict(batch=33), dict(batch=0),
                       dict(streak=13), dict(adaptive=1), dict(max_sites=9), dict(max_sites=0), dict(model='other')]:
            self.assertEqual(self.request('/api/start', OPTIONS | change)[0], 400)
        self.assertEqual(self.request('/api/pause', {})[0], 409)
        self.assertFalse(self.out.exists())

    def test_explicit_per_run_consent(self):
        self.server.can_share = False
        self.assertEqual(self.request('/api/start', OPTIONS | dict(share_data=True))[0], 400)
        self.server.can_share = True
        self.assertEqual(self.request('/api/start', OPTIONS | dict(share_data=1))[0], 400)
        self.server.job.trainer = lambda *args, **kw: dict(shared=kw.get('share_data',False))
        for settings in [dict(share_data=True), {}, dict(share_data=False)]:
            self.assertEqual(self.request('/api/start', OPTIONS | settings)[0], 200)
            self.assertIs(self.until('done')['report']['shared'], settings.get('share_data',False))

    def test_adaptive_and_fixed_requests(self):
        calls = []
        def record(model, lesson, emit, **settings):
            calls.append(settings)
            return dict(events=[], adaptive=settings['adaptive'])
        self.server.job.trainer = record
        for adaptive in (True, False):
            body = OPTIONS | {'adaptive': adaptive}
            self.assertEqual(self.request('/api/start', body)[0], 200)
            self.assertIs(self.until('done')['report']['adaptive'], adaptive)
            self.assertEqual(calls[-1], body)

    def test_pause_resume_complete_distinct_reports(self):
        self.assertEqual(self.request('/api/start', OPTIONS)[0], 200)
        self.assertTrue(self.ready.wait(2))
        self.assertEqual(self.request('/api/start', OPTIONS)[0], 409)
        self.assertEqual(self.request('/api/pause', {})[1]['status'], 'pausing')
        self.gate.set()
        data = self.until('paused')
        self.assertEqual(data['events'], [dict(step=1), dict(step=2)])
        self.assertFalse(self.out.exists())
        self.assertEqual(self.request('/api/resume', {})[0], 200)
        saved = self.until('done')
        self.assertEqual(saved['events'], saved['report']['events'])
        self.assertTrue(saved['report']['passed'])
        self.assertEqual(self.request('/api/start', OPTIONS)[0], 200)
        self.until('done')
        files = list(self.out.iterdir())
        self.assertEqual(len(files), 2)
        for path in files:
            self.assertEqual(path.suffix, '.json')
            self.assertEqual(json.loads(path.read_text()), saved['report'])

    def test_stop_while_paused(self):
        self.request('/api/start', OPTIONS)
        self.assertTrue(self.ready.wait(2))
        self.request('/api/pause', {})
        self.gate.set()
        self.until('paused')
        self.assertEqual(self.request('/api/stop', {})[0], 200)
        self.assertIsNone(self.until('stopped')['report'])
        self.assertFalse(self.out.exists())

    def test_stop_during_computation(self):
        self.request('/api/start', OPTIONS)
        self.assertTrue(self.ready.wait(2))
        self.request('/api/stop', {})
        self.assertEqual(self.request('/api/start', OPTIONS)[0], 409)
        self.until('stopping')
        self.gate.set()
        self.until('stopped')
        self.assertFalse(self.out.exists())

    def test_error_no_report(self):
        def fail(*args, **kwargs):
            raise RuntimeError('simulated failure')
        self.server.job.trainer = fail
        self.request('/api/start', OPTIONS)
        data = self.until('error')
        self.assertIn('simulated failure', data['error'])
        self.assertIsNone(data['report'])
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
