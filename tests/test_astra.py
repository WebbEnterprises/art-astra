"""No checkpoint. Test Astra control flow with real scalar previews on CPU."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import astra as A
import torch


class Learner:
    nb = d_in = 2

    def __init__(self):
        self.layers = [SimpleNamespace(weight=torch.zeros(1, self.d_in))
                       for _ in range(self.nb)]
        self.tok = SimpleNamespace(decode=lambda *_args, **_kwargs: 'Alpha')

    def dp(self, b):
        return self.layers[b]

    @staticmethod
    def round_w(v):
        return v.bfloat16().float()


class TestAstra(unittest.TestCase):
    def setUp(self):
        self.L = Learner()
        self.D = SimpleNamespace(L=self.L, tick=Mock(), rows=[dict(term='Old')],
                                 checked=None, just=None, out=set(), settle_in=Mock(),
                                 broken=Mock(return_value=([], [])))
        self.items = [dict(q='Test?', term='Alpha', tg=[1, 2])]
        self.a = A.S.make_entry(self.L, 0, 0, 0., .03125)
        self.b = A.S.make_entry(self.L, 0, 1, 0., .0625)
        self.c = A.S.make_entry(self.L, 1, 0, 0., .015625)

    def unchanged(self):
        for layer in self.L.layers:
            self.assertEqual(layer.weight.count_nonzero().item(), 0)

    @staticmethod
    def offer(*patches):
        return [dict(patch=p, worst=.1) for p in patches]

    @staticmethod
    def doc(doc, opts):
        doc.update(resolver={}, blocks=[], joint_sites=len(opts))
        return opts

    def test_same_or_cross_block_and_limits(self):
        branch = [self.a]
        self.assertTrue(A.allowed(self.b, branch, None, ()))
        self.assertFalse(A.allowed(self.a, branch, None, ()))
        self.assertFalse(A.allowed(self.b, branch, 1, ()))
        self.assertTrue(A.allowed(self.c, branch, 1, ()))
        self.assertFalse(A.allowed(self.c, branch, 1, (1,)))
        self.assertEqual(A.shortlist(self.offer(self.b, self.c, self.a), branch, 1, ()),
                         self.offer(self.c))
        for limits in (dict(max_sites=0), dict(max_sites=9), dict(cap=.08001),
                       dict(max_sites=1, per_block=2), dict(probes=0)):
            with self.assertRaises(ValueError):
                A.search(self.D, self.items, {}, **limits)
        self.unchanged()

    def test_subset_drops_earlier_touch_and_rechecks_guard(self):
        def propose(L, items, doc, *args):
            return self.doc(doc, self.offer(self.c) if L.dp(0).weight.any() else [])

        def leads(L, items):
            if L.dp(1).weight.any():
                return [.1]
            return [-.1 if L.dp(0).weight.any() else -.4]

        event = {}
        with patch.object(A.R, 'propose', propose), patch.object(A, 'actual', leads), \
                patch.object(A, 'partial', return_value=(-.4, self.offer(self.a))):
            selected = A.search(self.D, self.items, event, max_sites=2)
        self.assertEqual(selected, [self.c])
        self.assertEqual([x.args[0] for x in self.D.broken.call_args_list], [0, 1])
        self.assertTrue(any(t['kind'] == 'subset' and t.get('pass') for t in event['tests']))
        self.unchanged()

    def test_guard_rejection_reviews_without_installing(self):
        def propose(L, items, doc, *args):
            return self.doc(doc, self.offer(self.a))

        def broken(b):
            self.assertTrue(self.L.dp(b).weight.any())
            self.D.checked = self.D.just = 'trial only'
            return [0], [-1.]

        self.D.broken.side_effect = broken
        with patch.object(A.R, 'propose', propose), \
                patch.object(A, 'actual', lambda L, _: [.1 if L.dp(0).weight.any() else -.2]):
            result = A.tiny_edit(self.D, self.items, max_sites=1)
        self.assertFalse(result['ok'])
        self.assertEqual(result['weights'], 0)
        event = self.D.astra_events[-1]
        self.assertEqual(event['status'], 'review')
        self.assertTrue(any(r.get('guard_ids') == [0] for r in event['review']))
        self.assertIsNone(self.D.checked)
        self.assertIsNone(self.D.just)
        self.D.settle_in.assert_not_called()
        self.unchanged()

    def test_zero_sensitivity_no_candidate(self):
        # Negative lead but every candidate has zero tangent. Use the real
        # Cauchy screen, interval logic and partial-search entry point.
        facts = [(0, 0, 0, -.5, [torch.zeros(1, 1)] * 2, [torch.ones(1, 2)] * 2)]
        event = {}
        with patch.object(A.R, '_trace', return_value=([[0]], [[0]], facts)), \
                patch.object(A, 'actual', return_value=[-.5]):
            self.assertIsNone(A.search(self.D, self.items, event, max_sites=2))
        self.assertEqual(event['steps'][0]['options'], 0)
        self.assertTrue(event['review'])
        self.D.broken.assert_not_called()
        self.unchanged()

    def test_stale_second_site_restores_first(self):
        bad = dict(self.c, before=.125)
        with self.assertRaisesRegex(ValueError, 'stale'):
            A.S.install(self.L, [self.a, bad])
        self.unchanged()


if __name__ == '__main__':
    unittest.main()
