"""Synthetic cache, no decoder or checkpoint needed."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import retention as R
import torch


class FakeBank:
    def __init__(self, L, fast, rows, keep, *, exact):
        assert exact and not torch.is_grad_enabled()
        self.h, self.kw, self.pos = [torch.zeros(8)], {}, []
        self.starts, self.values = [], [.2] * len(rows)

    def leads(self, start, *, store, exact):
        assert exact and not store and not torch.is_grad_enabled()
        self.starts.append(start)
        return self.values


class ReplayTests(unittest.TestCase):
    def setUp(self):
        layers = [SimpleNamespace(weight=torch.zeros(2, 2)) for _ in range(9)]
        self.L = SimpleNamespace(layers=layers, dp=layers.__getitem__, d_out=2,
                                 nb=len(layers), dec=object(), stops={9}, stop_tok=9,
                                 tok=SimpleNamespace(decode=lambda ids: 'yes'),
                                 encode=lambda q: [1, 2])
        self.held = [dict(q=str(i), term='yes', forms=['yes'], rivals=[],
                          tokens=[3], right=True, text='yes') for i in range(4)]
        bank = patch.object(R.M, 'Bank', FakeBank)
        ask = patch.object(R.bench, 'ask', side_effect=self.ask)
        bank.start()
        self.addCleanup(bank.stop)
        self.calls = ask.start()
        self.addCleanup(ask.stop)

    def ask(self, L, rows, *, alone):
        self.assertTrue(alone)
        return [dict(item, right=item['q'] != '1') for item in rows]

    def test_mixed_fallback(self):
        r = R.Replay(self.L, self.held)
        self.assertEqual(r.cache_bytes, 32)
        r._bank.values = [.1, -.3, .02, float('nan')]
        self.held[1]['q'] = 'changed externally'
        v = r.check(7)
        self.assertEqual((v['held'], v['decoded'], v['fast'], v['out']), (4, 3, 1, [1]))
        self.assertEqual(r._bank.starts, [4])
        self.assertEqual([x['q'] for x in self.calls.call_args.args[1]], ['1', '2', '3'])

    def test_prefix_and_multiple_touches(self):
        r = R.Replay(self.L, self.held)
        self.L.dp(8).weight.data[0, 0] = .01
        r.check(8)
        self.L.dp(5).weight.data[0, 0] = .02
        r.check(8)  # Incomplete caller hint. Back up to c=4.
        self.L.dp(2).weight.data[0, 0] = .03
        r.check(8)
        for b in (2, 5):
            self.L.dp(b).weight.data.zero_()
        r.check(8)  # Reuse original checkpoints only.
        self.assertEqual(r._bank.starts, [8, 4, 0, 8])
        self.assertEqual(self.L.dp(8).weight[0, 0], .01)
        self.calls.assert_not_called()

    def test_unknown_invalidated_and_budget(self):
        r = R.Replay(self.L, self.held)
        self.assertEqual(r.check(None)['decoded'], 4)
        r.invalidate()
        self.assertEqual(r.cache_bytes, 0)
        self.assertEqual(r.check(7)['out'], [1])
        self.assertEqual(R.Replay(self.L, self.held, max_mb=0).check(8)['fast'], 0)
        self.assertEqual(R.Replay(self.L, []).check(None)['held'], 0)
        with self.assertRaises(ValueError):
            r.check(9)

    def test_bad_parent_row_never_fast(self):
        self.held[1]['right'] = False
        r = R.Replay(self.L, self.held)
        v = r.check(2)
        self.assertEqual((v['fast'], v['out']), (3, [1]))
        self.L.suffix = 'new template'
        self.assertEqual(r.check(4)['decoded'], 4)
        self.assertEqual(r.keep, ())
