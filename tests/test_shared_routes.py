"""A fixed synthetic Jacobian isolates the necessary screen and alternative paths."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import shared_routes as S


class Packed(unittest.TestCase):
    def test_hardest_considers_the_best_alternative(self):
        groups=[[0,1],[2,3]]
        paths=[[0],[1],[2,3],[4]]
        m=np.array([-100,.05,-.05,.2,-.025])
        self.assertEqual(S.bottleneck(groups,paths,m,.045),paths[2:])
        self.assertEqual(S.bottleneck(groups,paths,m+1,.045),[])

    def test_five_path_pairs_are_independent_and_require_every_prompt(self):
        L=SimpleNamespace(nb=2,d_in=2,dp=lambda b:SimpleNamespace(weight=torch.zeros(1,2)))
        paths=[[i] for i in range(10)]
        groups=[list(range(2*j,2*j+2)) for j in range(5)]
        # Alternating viable spelling. Column 1 fails only on the last prompt.
        facts=[]
        for i in range(10):
            margin=-.01 if (i//2)%2==i%2 else -3.
            G=[torch.ones(1,1),torch.zeros(1,1)]
            X=[torch.tensor([[1.,2. if i<8 else -2.]]),torch.ones(1,2)]
            facts.append((i,0,0,margin,G,X))
        systems=(groups,paths,facts)
        memo=[]
        doc={}
        with patch.object(S.base,'_trace',return_value=systems) as trace:
            proposals=S.propose(L,[{}]*5,doc,trace_cache=memo)
        self.assertEqual(trace.call_args.kwargs['path_batch'],10)
        self.assertIs(memo[0][2],facts)
        self.assertEqual(len(proposals),2)
        self.assertEqual(doc['joint_sites'],1)
        self.assertEqual(doc['total_sites'],4)
        for e in proposals:
            self.assertEqual((e['patch']['b'],e['patch']['index']),(0,0))
            self.assertEqual(len(e['predicted']),5)
            self.assertGreaterEqual(min(e['predicted']),.045)
            self.assertLessEqual(abs(e['patch']['delta']),.08)

    def test_bad_width_fails_before_tracing(self):
        for width in (0,True,11):
            with self.assertRaises(ValueError):
                S.base._trace(None,[],{},path_batch=width)

    def test_partial_gain_cannot_hide_a_loss(self):
        from coverage_probe import gains
        def answered(bits):
            return [dict(q=str(i),right=bool(z)) for i,z in enumerate(bits)]
        self.assertEqual(gains(answered([1,0,0]),answered([0,1,1])),-1)
        self.assertEqual(gains(answered([1,0,0]),answered([1,0,1])),1)
        with self.assertRaises(ValueError):
            gains(answered([1,0]),answered([1]))

    def test_no_common_scalar_still_suggests_a_subset(self):
        import coverage_probe as C
        L=SimpleNamespace(nb=1,d_in=2,dp=lambda b:SimpleNamespace(weight=torch.zeros(1,2)))
        def trace(L,fit,doc,**kw):
            self.assertTrue(kw['weakest_only'])
            doc['resolver'].update(forward_passes=1,backward_passes=1)
            g=[torch.tensor([[4.]])]
            x=[torch.tensor([[1.,0.]])]
            y=[torch.tensor([[0.,1.]])]
            facts=[(i,0,0,-.05,g,v) for i,v in enumerate([x,x,y])]
            return [[0],[1],[2]],[[0],[1],[2]],facts
        with patch.object(C.R,'_trace',trace):
            a=C.shortlist(L,[dict(right=False)]*3,set(),{})
            b=C.shortlist(L,[dict(right=False)]*3,{(0,0)},{})
        self.assertEqual(a[0]['predicted'],2)
        self.assertEqual(a[0]['patch']['index'],0)
        self.assertEqual(b[0]['patch']['index'],1)
