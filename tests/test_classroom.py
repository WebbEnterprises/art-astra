"""Exercise the real teaching policy against a table of synthetic replies."""
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import classroom as C
import torch


class Model:
    nb, d_in, d_out, stops, store_dtype = 1, 4, 1, {99}, torch.bfloat16
    def __init__(self):
        self.weight = torch.zeros(1, self.d_in)

    def dp(self, block):
        return self

    def round_w(self, w):
        return w.bfloat16().float()


class FakeGuard:
    def __init__(self, L, held):
        self.held, self.cache_bytes = held, 4

    def check(self, b):
        return dict(out=[], held=len(self.held), fast=len(self.held), decoded=0, seconds=0.)

    def invalidate(self):
        pass


class TestClassroom(unittest.TestCase):
    def setUp(self):
        self.raw = dict(title='Test',
                        protect=[dict(q='guard', answer='Guard')],
                        concepts=[dict(name='Term', answer='Term', questions=['a', 'b'],
                                       contrast=[dict(q='c', answer='Other')],
                                       practice=['p1', 'p2', 'p3', 'p4', 'p5'])],
                        audit=[dict(q='audit', answer='Term')])
        self.L = Model()
        self.calls, self.events, self.fits = [], [], []
        self.correct = lambda q, n: (q in ('guard', 'c') or
                                     q in ('a', 'b', 'p1') and n >= 1 or
                                     q in ('p2', 'p3', 'p4') and n >= 2)
        self.no_stop = set()

    def decode(self, L, qs, batch, stats):
        self.calls.append(qs)
        replies = []
        for q in qs:
            answer = {'guard': 'Guard', 'c': 'Other'}.get(q, 'TERM.')
            right = self.correct(q, int(L.weight.count_nonzero()))
            replies.append(dict(text=answer if right else 'Miss', tokens=[1], stop=q not in self.no_stop))
        return replies

    def search(self, desk, items, rec, **kw):
        self.fits.append(([r['q'] for r in items], [r['q'] for r in desk.rows]))
        self.assertTrue(desk.reuse)
        self.assertEqual(desk.exposure.n, 0)
        self.assertEqual(desk.exposure.held, desk.rows)
        i = int(desk.L.weight.count_nonzero())
        p = C.split.make_entry(self.L, 0, i, 0., .03125)
        desk.notify('probe', kind='finish', patch=[p])
        self.assertEqual(desk.broken(0), ([], None))
        return [p]

    def lesson(self, **options):
        with TemporaryDirectory() as d, ExitStack() as s:
            path = Path(d)/'lesson.json'
            path.write_text(json.dumps(self.raw))
            for obj, name, val in [
                (C.exam, 'workers', lambda n: nullcontext()), (C.exam, 'decode', self.decode),
                (C.train, 'fingerprint', lambda p: 'mock'), (C.bench, 'load', lambda p: self.L),
                (C.pilot, 'spill', lambda L: None), (C, 'Replay', FakeGuard),
                (C, 'Exposure', lambda L, held: SimpleNamespace(n=len(held))),
                (C.astra, 'search', self.search)]:
                s.enter_context(patch.object(obj, name, val))
            doc = C.run('mock', path, self.events.append, **options)
            self.assertEqual(doc['events'], self.events)
            json.dumps(doc, allow_nan=False)
            return doc

    def test_tie_breaker_defers_until_a_competing_option_exists(self):
        a,b,c = [dict(patch=dict(delta=n)) for n in (.03,.06,.031)]
        held = [dict(q='guard')]
        exposure=C.RankedExposure(self.L,held)
        with patch.object(C,'Exposure') as build:
            build.return_value.n=1
            build.return_value.rank.return_value=[c,a,b]
            self.assertEqual(exposure.rank([a,b]),[a,b])
            build.assert_not_called()
            self.assertEqual(exposure.rank([a,b,c]),[c,a,b])
            exposure.rank([a,c])
            self.assertEqual(exposure.n,1)
            build.assert_called_once_with(self.L,held)

    def test_fixed_two_progression_and_frozen_audit(self):
        doc = self.lesson(adaptive=False, streak=2)
        maps = [e for e in self.events if e['phase'] in ('map', 'teach')]
        self.assertTrue(maps)
        self.assertTrue(all(e['shape']==dict(total=1,rows=1,cols=4) for e in maps))
        checks = [e for e in self.events if 'observation' in e]
        self.assertTrue(all(e['phase']=='proof' for e in checks))
        self.assertEqual(checks[0]['observation'],
                         dict(before='Miss', after='TERM.', grade='pass', group=1, count=2))
        self.assertFalse(doc['adaptive'])
        self.assertEqual(doc['concepts'][0]['required'], 2)
        self.assertEqual(doc['status'], 'practice_passed')
        self.assertEqual(doc['net_weights'], 2)
        self.assertEqual(doc['audit_correct'], 0)
        self.assertEqual(self.fits, [(['a', 'b'], ['guard', 'c']),
                                    (['p2'], ['guard', 'a', 'b', 'c', 'p1'])])
        self.assertEqual(self.calls[-1], ['audit'])
        self.assertFalse(any('audit' in qs for qs in self.calls[:-1]))
        self.assertFalse(any('p5' in qs for qs in self.calls))
        self.assertEqual([e['streak'] for e in self.events if e.get('role') == 'practice'], [1, 0, 1, 2])

    def test_adaptive_immediate_success(self):
        doc = self.lesson()
        self.assertTrue(doc['adaptive'])
        self.assertEqual(doc['status'], 'practice_passed')
        self.assertEqual([r['q'] for r in doc['before'] if r['cid']=='practice'], ['p1'])
        self.assertEqual(doc['concepts'][0]['required'], 1)
        self.assertNotIn('p2', sum(self.calls, []))

    def test_adaptive_miss_then_three_new_successes(self):
        self.correct = lambda q,n: q != 'p1' or n > 0
        doc = self.lesson()
        self.assertEqual(self.fits[0][0], ['p1'])
        progress = doc['concepts'][0]
        self.assertTrue(progress['first_missed'] and progress['passed'])
        self.assertEqual((progress['fresh'], progress['required'], progress['streak']), (4, 3, 3))
        self.assertNotIn('p5', sum(self.calls, []))

    def test_adaptive_second_miss_resets_goal(self):
        self.raw['concepts'][0]['practice'].append('p6')
        self.correct = lambda q,n: n >= {'p1':1, 'p3':2}.get(q,0)
        doc = self.lesson()
        self.assertEqual(doc['status'], 'practice_passed')
        self.assertEqual([e['streak'] for e in self.events if e.get('role')=='practice'],
                         [0,1,0,1,2,3])
        self.assertEqual([g['questions'] for g in doc['groups']], [['p1'],['p3']])

    def test_adaptive_fresh_supply_exhausted(self):
        self.raw['concepts'][0]['practice'] = ['p1','p2','p3']
        self.correct = lambda q,n: q != 'p1' or n > 0
        doc = self.lesson()
        self.assertEqual(doc['status'], 'review')
        self.assertFalse(doc['audit'] or doc['concepts'][0]['passed'])
        self.assertEqual(doc['concepts'][0]['streak'], 2)
        self.assertFalse(any('audit' in qs for qs in self.calls))

    def test_adaptive_no_practice_cannot_pass(self):
        self.raw['concepts'][0]['practice'] = []
        self.correct = lambda q,n: True
        doc = self.lesson()
        self.assertEqual(doc['status'], 'review')
        self.assertEqual(doc['concepts'][0]['fresh'], 0)

    def test_unstopped_guard_stops_all_work(self):
        self.no_stop.add('guard')
        doc = self.lesson()
        self.assertEqual(doc['status'], 'review')
        self.assertFalse(self.fits or doc['audit'])
        self.assertEqual(self.calls, [['guard'], ['guard']])

    def test_repair_guard_before_practice(self):
        self.correct = lambda q, n: (n != 1 if q == 'guard' else q == 'c' or n >= 1)
        doc = self.lesson()
        self.assertEqual([r['kind'] for r in doc['groups']], ['initial', 'recovery'])
        self.assertEqual(self.fits[1][0], ['guard'])
        self.assertEqual(doc['status'], 'practice_passed')

    def test_separate_contrast(self):
        self.correct = lambda q, n: q == 'guard' or n >= (2 if q == 'c' else 1)
        doc = self.lesson()
        self.assertEqual([g['kind'] for g in doc['groups']], ['initial', 'contrast'])
        self.assertEqual(self.fits[1], (['c'], ['guard', 'a', 'b']))

    def test_repair_limit(self):
        self.correct = lambda q, n: q != 'a'
        doc = self.lesson()
        self.assertEqual(doc['status'], 'review')
        self.assertEqual(len(self.fits), 2)
        self.assertFalse(doc['audit'])

    def test_duplicate_and_normalization(self):
        self.assertEqual(C.normalize('  A  B? '), 'a b')
        self.raw['audit'][0]['q'] = ' A? '
        with self.assertRaises(ValueError):
            C.parse(self.raw)


if __name__ == '__main__':
    unittest.main()
