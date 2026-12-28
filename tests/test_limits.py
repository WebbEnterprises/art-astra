import unittest
from unittest.mock import patch
import numpy as np
import astra as A, direct_search as D
from floors.sparse import limits, bf
from tests.test_astra import Learner
from types import SimpleNamespace
import train
import json


class TestLimits(unittest.TestCase):
    def test_bf16(self):
        w=np.array([0.,0.,0.,0.])
        a=np.array([[1.,-1.,0.,1.],[-1.,1.,1.,-2.]])
        m=np.array([-.001,.10])
        good,x,y=D.intervals(a,m,[0,1],w,*limits(w,.08),.045)
        self.assertEqual(good.tolist(),[True,True,False,False])
        for d in (x[good],y[good]):
            self.assertTrue(np.array_equal(bf(d),d))
            self.assertTrue((abs(d)<=.08).all())
            self.assertTrue((a[:,good]*d+m[:,None]>=.045).all())

    def test_independent_recovery(self):
        from reproduce import match,load
        hits=match(load('results/direct.json'),load('results/verify19.json'))
        self.assertEqual(len(hits),1)
        self.assertGreaterEqual(hits[0]['verified_floor'],.045)

    def test_solved(self):
        doc={}
        def propose(L,items,log,*args):
            log.update(paths=[dict(prompt=0,traces=[dict(lead=.02)])])
            return []
        with patch.object(A.R,'propose',propose):
            x=A.search(SimpleNamespace(L=Learner(),tick=lambda *a:None),[{'q':'x'}],doc)
        self.assertEqual(x,[])

    def test_nonfinite(self):
        L=Learner()
        desk=SimpleNamespace(L=L,tick=lambda *a:None)
        def suggest(L,items,doc,*args):
            doc.update(resolver={},blocks=[],joint_sites=1)
            return [dict(patch=A.S.make_entry(L,0,0,0.,.03125),worst=.2)]
        with patch.object(A.R,'propose',suggest),patch.object(A,'actual',return_value=[float('nan')]):
            self.assertIsNone(A.search(desk,[dict(q='x')],{},max_sites=1))
        self.assertEqual(L.dp(0).weight.count_nonzero(),0)

    def test_distinct_questions(self):
        with self.assertRaises(ValueError):
            train.parse(dict(groups=[dict(answer='Alpha',questions=['Any?'])],
                             audit=[dict(q='  any?',answer='Alpha')]))

    def test_settle_fault(self):
        L=Learner()
        def fault(*a):raise RuntimeError('fault')
        desk=SimpleNamespace(L=L,tick=lambda *a:None,settle_in=fault,out=set())
        p=A.S.make_entry(L,0,0,0.,.03125)
        with patch.object(A,'search',return_value=[p]),self.assertRaises(RuntimeError):
            A.tiny_edit(desk,[dict(q='x',term='Alpha',tg=[1,2])])
        self.assertTrue(desk.astra_invalid)
        self.assertEqual(L.dp(0).weight.count_nonzero(),0)
