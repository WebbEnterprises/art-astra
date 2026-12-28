"""Synthetic capture and ranking tests, with no model or file downloads."""
from copy import deepcopy
from math import sqrt
import unittest
import torch
from protection import Exposure


class Fake:
    def __init__(self):
        self.nb, self.d_in, self.calls = 2, 3, 0
        self.layers = [torch.nn.Identity() for _ in range(self.nb)]
    def dp(self,b):
        return self.layers[b]
    def encode(self,q):
        return q
    def hidden(self,ids):
        self.calls += 1
        self.ids = ids
        z = torch.stack((ids.float(),torch.ones_like(ids).float(),torch.zeros_like(ids).float()),-1)
        # Inject huge padding noise in a known short row.
        if ids.shape == (2,4):
            z[1,2:] = 10000.
        z[0,0,0] *= -1
        before = z.clone()
        self.layers[0](z)
        torch.testing.assert_close(z,before)
        self.layers[1](2*z)


def proposal(i,d,b=0):
    return dict(patch=dict(index=i,b=b,delta=d,col=i%3),worst=.1)


class TestExposure(unittest.TestCase):
    held = [dict(q=[1,2],tokens=[3,4]),dict(q=[4],tokens=[5])]
    def test_exact_positions_no_padding_and_one_pass(self):
        L = Fake()
        x = Exposure(L,self.held)
        self.assertEqual(x.n,2)
        # Position 0 is ordinary in row 1, but predicts the answer in row 2.
        # Last answer tokens at positions 3 and 1 predict stop in each row.
        expected = sqrt(((1+4*(4+9+16))/13+(16+25)/2)/2)
        e = x.rank([proposal(0,-.02,1)])[0]
        self.assertAlmostEqual(e["activation_rms"],2*expected,places=5)
        self.assertAlmostEqual(e["exposure"],.04*expected,places=6)
        self.assertAlmostEqual(e["exposure_peak"],.2)
        self.assertEqual(e["activation_peak"],10)
        self.assertEqual(L.calls,1)
        self.assertTrue(all(not m._forward_pre_hooks for m in L.layers))
    def test_bounded_ranking_and_no_mutation(self):
        x = Exposure(Fake(),self.held)
        opts = [proposal(0,.01),proposal(1,-.0109),proposal(2,.0111)]
        orig = deepcopy(opts)
        got = x.rank(opts)
        self.assertEqual([e["patch"]["index"] for e in got],[1,0,2])
        self.assertEqual(x.rank(opts,slack=0)[0]["patch"]["index"],0)
        self.assertEqual(opts,orig)
        self.assertIsNot(got[0]["patch"],opts[1]["patch"])
    def test_no_sample_keeps_order(self):
        L = Fake()
        opts = [proposal(1,.03),proposal(0,.01)]
        for sample,limit in (([],32),(self.held,0),([dict(q=[1]*161,tokens=[])],1)):
            self.assertEqual(Exposure(L,sample,limit).rank(opts),opts)
        self.assertEqual(L.calls,0)
    def test_ties_use_peak_then_stable_order(self):
        x = Exposure(Fake(),self.held)
        x.rms[0][:]=1
        x.peak[0][:]=torch.tensor([4.,1.,1.])
        self.assertEqual([v["patch"]["index"] for v in
            x.rank([proposal(i,.02) for i in [0,2,1]])],[2,1,0])
    def test_memory_ceiling_and_cleanup_after_error(self):
        L=Fake()
        x=Exposure(L,[dict(q=[1]*99,tokens=[2])]*80,limit=100)
        self.assertLessEqual(x.padded_tokens,1024)
        self.assertEqual(L.calls,1)
        def fail(ids):
            raise RuntimeError("injected error")
        L.hidden=fail
        with self.assertRaises(RuntimeError):
            Exposure(L,self.held)
        self.assertTrue(all(not m._forward_pre_hooks for m in L.layers))


if __name__=="__main__":
    unittest.main()
