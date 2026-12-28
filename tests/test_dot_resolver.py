"""Synthetic algebra only. Run python -m unittest tests.test_dot_resolver."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arms import dot_resolver as R
import torch


class TestResolver(unittest.TestCase):
    def test_uneven_reverse_sweeps(self):
        # Each batch row has an independent known linear derivative.
        z = torch.zeros((4, 3), requires_grad=True)
        coeff = torch.arange(1., 25.).reshape(4, 2, 3)
        margins = (coeff * z[:, None, :]).sum(-1)
        tasks = [[(0, 0)], [(1, 1), (1, 0)], [], [(3, 0), (3, 1)]]
        result = list(R._sweeps(margins, tasks, [z]))
        self.assertEqual(len(result), 5)
        for owner, (i, r), g in result:
            self.assertEqual(owner, i)
            torch.testing.assert_close(g[0], coeff[owner, r])

    def test_screen_matches_dense(self):
        gen = torch.Generator().manual_seed(147)
        for scale in (.0, .03, .35, 10.):
            facts = []
            for k, t in enumerate([7, 5, 3, 9, 2]):
                g = torch.randn(t, 31, generator=gen)
                x = torch.randn(t, 47, generator=gen) * scale
                g[:, 0] = 0.
                x[:, 1] = 0.
                facts.append((k, 0, 0, .04-.05*k, [g], [x]))
            routes = [[0, 2], [1], [3], [4], []]
            found = R._reachable(facts, routes, 0, .045, .08)
            target = R.D.reachable([(k, t, r, m, [g[0].double()], [x[0].double()])
                                    for k, t, r, m, g, x in facts], routes, 0, .045, .08)
            self.assertEqual(found.tolist(), target.tolist())

    def test_real_bank_positions_on_algebraic_inputs(self):
        # No trained weights or model. Sum one-hot vectors along time, with a
        # hook and a small fixed readout so the stock Bank.lead is exercised.
        layer = torch.nn.Identity()
        def hidden(ids):
            return layer(torch.nn.functional.one_hot(ids, 8).float()).cumsum(dim=1)
        w = torch.arange(64.).reshape(8, 8) / 1024
        L = SimpleNamespace(nb=1, dp=lambda b: layer, hidden=hidden, head_w=w,
                            head_b=None, softcap=None, stops={6, 7},
                            logits_of=lambda h: h @ w.T)
        rows = [dict(ids=[1, 2], tg=[3, 4, 6]), dict(ids=[1, 2], tg=[5, 6]),
                dict(ids=[3, 4, 3], tg=[1, 6])]
        raw, parts, sweeps = R._trace_batch(L, rows)
        self.assertEqual(sweeps, 6)
        weak_raw, weak, n = R._trace_batch(L, rows, weakest_only=True)
        self.assertEqual(n, 1)
        self.assertEqual(weak_raw, raw)
        for subset, complete in zip(weak, parts):
            self.assertEqual(len(subset), 1)
            expect=min(complete,key=lambda f:f[3])
            self.assertEqual(subset[0][:4], expect[:4])
            torch.testing.assert_close(subset[0][4][0],expect[4][0])
        self.assertFalse(layer._forward_hooks)
        for k, row in enumerate(rows):
            other, solo, _ = R._trace_batch(L, [row])
            self.assertEqual(raw[k], [dict(t, owner=k) for t in other[0]])
            for a, b in zip(parts[k], solo[0], strict=True):
                self.assertEqual(a[:4], (k, *b[1:4]))
                torch.testing.assert_close(a[4][0], b[4][0])
                torch.testing.assert_close(a[5][0], b[5][0])

    def test_four_routes_and_fallback(self):
        items = [dict(term='a', q='a'), dict(term='b', q='b')]
        L = SimpleNamespace(nb=1, d_in=3, stop_tok=9,
                            dp=lambda b: SimpleNamespace(weight=torch.zeros(2, 3)),
                            encode=lambda q: [2, 5] if q == 'a' else [4],
                            tok=SimpleNamespace(encode=lambda t, **kwargs: [int(t.startswith(' '))]))
        # One valid route per prompt, directions must agree.
        def batch(L, rows):
            assert len(rows) == 4
            raw, parts = [], []
            for k, row in enumerate(rows):
                lead = -.01 if k in (0, 3) else -3.
                g = torch.tensor([[1., 0.]])
                x = torch.tensor([[1., -2., 0.]])
                raw.append([dict(owner=k, pos=t, lead=lead if t==r==0 else 3.,
                                 rival=2+r, right=token)
                            for t, token in enumerate(row['tg']) for r in range(2)])
                parts.append([(k, 0, 0, lead, [g], [x])])
            return raw, parts, 1
        doc = {}
        with patch.object(R, '_trace_batch', batch):
            res = R.propose(L, items, doc)
            fixed = R._trace(L, items, {'resolver': {}})
        with patch.object(R.D, 'trace_paths', return_value=fixed):
            self.assertEqual(res, R.D.propose(L, items, {}))
            self.assertEqual(len(res), 4)
            self.assertEqual(doc['joint_sites'], 2)
            self.assertEqual([t['prompt'] for t in doc['paths']], [0, 0, 1, 1])
            self.assertEqual([t['traces'][0]['owner'] for t in doc['paths']], list(range(4)))
            with patch.object(R, '_trace_batch', side_effect=RuntimeError('unsupported')):
                fallback = {}
                self.assertEqual(res, R.propose(L, items, fallback))
                self.assertEqual(fallback['resolver']['mode'], 'reference')


if __name__ == '__main__':
    unittest.main()
