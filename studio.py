"""Local Studio for one, fixed ART Astra lesson. Standard library until Start."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time
import share


ROOT = Path(__file__).resolve().parent
ACTIVE = {'running', 'pausing', 'paused', 'stopping'}
LIMITS = {'threads': (1, 64), 'batch': (1, 32), 'max_sites': (1, 8), 'streak': (1, 12)}


def _json(obj):
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(',', ':'))


def _script_data(obj):
    # Keep a user-provided title inside the data expression, even with </script>.
    return _json(obj).replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026')


def _render_studio(root, payload):
    """Build the same self-contained page for local runs and offline recordings."""
    template = (root / 'studio.html').read_text(encoding='utf-8')
    assets = [('/*__ASTRA_WEIGHT_CSS__*/', 'weight-map.css', 'style'),
              ('/*__ASTRA_WEIGHT_JS__*/', 'weight-map.js', 'script')]
    tokens = [('/*__ASTRA_TOKEN_CSS__*/', 'token-map.css', 'style'),
              ('/*__ASTRA_TOKEN_JS__*/', 'token-map.js', 'script')]
    for bundle in (assets, tokens):
        if not any(marker in template for marker, _, _ in bundle):
            continue
        for marker, filename, tag in bundle:
            if template.count(marker) != 1:
                raise ValueError(f'Expected one placeholder for {filename}')
            source = (root / filename).read_text(encoding='utf-8')
            if f'</{tag}' in source.lower():
                raise ValueError(f'Unsafe inline closing tag in {filename}')
            template = template.replace(marker, source)
    if template.count('__ASTRA_DATA__') != 1:
        raise ValueError('Studio needs one data marker')
    # Do this last. No user-supplied title or question can stand in for an asset.
    return template.replace('__ASTRA_DATA__', _script_data(payload))


def _publish(folder, data):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, prefix='.astra-', suffix='.part',
                                     delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        name = time.strftime('astra-%Y%m%d-%H%M%S-') + secrets.token_hex(12) + '.json'
        os.replace(temporary, folder / name)
    finally:
        temporary.unlink(missing_ok=True)


class Job:
    """A single worker owns the lesson. Controls take effect at emit boundaries."""
    def __init__(self, model, lesson, out, trainer=None):
        self.model, self.lesson, self.out = str(model), str(lesson), Path(out)
        self.trainer = trainer
        self.lock = threading.Condition()
        self.worker = self.report = None
        self.start_at = self.end_at = None
        self.status, self.events, self.error = 'idle', [], ''

    def state(self):
        with self.lock:
            elapsed = 0. if self.start_at is None else (self.end_at or time.monotonic()) - self.start_at
            return dict(status=self.status, events=list(self.events), error=self.error,
                        elapsed=elapsed, report=self.report)

    def control(self, action, body):
        with self.lock:
            if action == 'start' and self.status not in ACTIVE:
                self.events, self.error, self.report = [], '', None
                self.start_at, self.end_at = time.monotonic(), None
                self.status = 'running'
                self.worker = threading.Thread(target=self._run, args=(body,), name='astra-trainer')
                try:
                    self.worker.start()
                except RuntimeError:
                    self.worker = None
                    self._finish('error', 'Unable to start trainer thread.')
            elif action == 'pause' and self.status == 'running':
                self.status = 'pausing'
            elif action == 'resume' and self.status in ('pausing', 'paused'):
                self.status = 'running'
            elif action == 'stop' and self.status in ACTIVE:
                self.status = 'stopping'
            else:
                return False
            self.lock.notify_all()
            return True

    def _checkpoint(self):
        if self.status == 'pausing':
            self.status = 'paused'
        while self.status == 'paused':
            self.lock.wait()
        if self.status == 'stopping':
            raise InterruptedError('Stopped in Studio')

    def emit(self, event):
        if not isinstance(event, dict):
            raise TypeError('Trainer events must be JSON objects')
        with self.lock:
            self.events.append(json.loads(_json(event)))
            self._checkpoint()

    def _finish(self, status, error=''):
        self.status, self.error, self.end_at = status, error, time.monotonic()

    def _run(self, options):
        try:
            run = self.trainer
            if run is None:
                from classroom import run
            with self.lock:
                self._checkpoint()
            report = run(self.model, self.lesson, self.emit, **options)
            if not isinstance(report, dict):
                raise TypeError('Trainer did not return a report')
            data = (_json(report) + '\n').encode()
            with self.lock:
                self._checkpoint()
                _publish(self.out, data)
                self.report = json.loads(data)
                self._finish('done')
        except BaseException as exc:
            with self.lock:
                if self.status == 'stopping':
                    self._finish('stopped')
                else:
                    self._finish('error', f'{type(exc).__name__}: {exc}'[:512])

    def close(self):
        self.control('stop', {})
        if self.worker is not None:
            self.worker.join()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, code, data, kind='application/json'):
        if kind == 'application/json':
            data = _json(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy',
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "img-src data: blob:; connect-src 'self'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _local(self, post=False):
        port = self.server.server_port
        hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        if port == 80:
            hosts.update(('127.0.0.1', 'localhost'))
        host = self.headers.get('Host')
        if host not in hosts or len(self.headers.get_all('Host', [])) != 1:
            return False
        origins = self.headers.get_all('Origin', [])
        if (origins or post) and origins != ['http://' + host]:
            return False
        if self.headers.get('Sec-Fetch-Site', 'none') not in ('none', 'same-origin'):
            return False
        if not post:
            return True
        tokens = self.headers.get_all('X-Astra-Token', [])
        return len(tokens) == 1 and secrets.compare_digest(tokens[0].encode(), self.server.token.encode())

    def do_GET(self):
        if not self._local():
            return self._reply(403, {'error': 'Local requests only'})
        if self.path == '/api/state':
            return self._reply(200, self.server.job.state())
        if self.path == '/':
            return self._reply(200, self.server.page, 'text/html')
        if self.path == '/demo' and self.server.demo is not None:
            return self._reply(200, self.server.demo, 'text/html')
        self._reply(404, {'error': 'Unknown route'})

    def do_POST(self):
        if not self._local(post=True):
            return self._reply(403, {'error': 'Invalid origin or token'})
        if self.path not in ('/api/start', '/api/pause', '/api/resume', '/api/stop'):
            return self._reply(404, {'error': 'Unknown route'})
        action = self.path[5:]
        try:
            lengths = self.headers.get_all('Content-Length', [])
            if ('Transfer-Encoding' in self.headers or len(lengths) != 1 or
                    self.headers.get_content_type() != 'application/json' or
                    not 0 < int(lengths[0]) <= 4096):
                raise ValueError
            body = json.loads(self.rfile.read(int(lengths[0])).decode('utf-8'))
            if type(body) is not dict:
                raise ValueError
            if action == 'start':
                switches = {'adaptive', 'share_data'}
                if any(type(body.get(k, False)) is not bool for k in switches):
                    raise ValueError
                if body.get('share_data') and not self.server.can_share:
                    raise ValueError
                if body.keys() - switches != LIMITS.keys() or any(
                        type(body[k]) is not int or not lo <= body[k] <= hi
                        for k, (lo, hi) in LIMITS.items()):
                    raise ValueError
            elif body:
                raise ValueError
        except (ValueError, RecursionError):
            return self._reply(400, {'error': 'Invalid control request'})
        if not self.server.job.control(action, body):
            return self._reply(409, {'error': 'Action unavailable in current state'})
        self._reply(200, self.server.job.state())


def create_server(model, lesson, out, port=8765, *, root=ROOT, trainer=None):
    """Only the configured page, demo and in-memory state are readable."""
    if Path(out).resolve().is_relative_to(Path(model).resolve()):
        raise ValueError('Use a report folder outside the model directory')
    title = json.loads(Path(lesson).read_text(encoding='utf-8-sig'))['title']
    if not isinstance(title, str):
        raise ValueError('Lesson title must be text')
    token = secrets.token_urlsafe(32)
    payload = dict(mode='live', token=token, title=title, threads=4,
                   can_share=share._credential() is not None)
    page = _render_studio(root, payload).encode()
    demo = root / 'ART-Astra-v2.html'
    demo_bytes = demo.read_bytes() if demo.is_file() else None
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.can_share = payload['can_share']
    server.job = Job(model, lesson, out, trainer)
    server.token, server.page, server.demo = token, page, demo_bytes
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--lesson', default='examples/lesson.json')
    ap.add_argument('--out', default='runs')
    ap.add_argument('--port', default=8765, type=int)
    args = ap.parse_args()
    with create_server(args.model, args.lesson, args.out, args.port) as server:
        print(f'Studio at http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.job.close()


if __name__ == '__main__':
    main()
