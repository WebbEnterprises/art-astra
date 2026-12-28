import unittest,run,torch,numpy as np
from arms import sequential as seq,split as S
from floors.dual import certify
class Mock:
    d_in=2;nb=3
    def __init__(self):
        self.blocks=[torch.nn.Linear(2,1,bias=False) for _ in range(3)]
        for layer in self.blocks:layer.weight.data.zero_()
    def dp(self,b):return self.blocks[b]
    def round_w(self,x):return x.bfloat16().float()
class TestSplitting(unittest.TestCase):
    def setUp(self):
        self.L=Mock()
        self.bank=(np.arange(3),np.zeros(3,dtype=int),np.array([[1.,1.],[3.,3.],[3.,3.]]),np.zeros(3),np.array([-.35,-.35]))
    def test_partial(self):
        opts=seq.shortlist(self.L,self.bank,[(0,),(0,)],[],.08)
        self.assertEqual([a['b'] for a in opts],[1,2,0]);self.assertLess(opts[0]['slack'],0)
        self.assertEqual(seq.shortlist(self.L,self.bank,[(0,),(0,)],[1],.08)[0]['b'],2)
    def test_pair(self):
        p=S.plan(self.L,self.bank,'split')[0]['patch']
        self.assertEqual([v['b'] for v in p],[1,2]);self.assertEqual(S.plan(self.L,self.bank,'single'),[])
        with S.preview(self.L,p):
            self.assertGreater(self.L.dp(1).weight.sum().item(),0)
            with self.assertRaises(ValueError):S.install(self.L,p)
        self.assertTrue(all(float(a.weight.detach().sum())==0 for a in self.L.blocks))
    def test_partial_exception_unwinds(self):
        p=S.plan(self.L,self.bank,'split')[0]['patch']
        p[-1]['before']=.3
        with self.assertRaises(ValueError):
            with S.preview(self.L,p):pass
        self.assertTrue(all(float(a.weight.detach().sum())==0 for a in self.L.blocks))
    def test_full_bound(self):
        A=np.array([[1.]*5+[3.,3.]])
        blocks=[0]*5+[1,2]
        self.assertTrue(certify(A,[.35],blocks,{},1)['excluded'])
        self.assertFalse(certify(A,[.35],blocks,{},2,distinct=True)['excluded'])
        self.assertTrue(certify(A[:,:5],[.35],blocks[:5],{},4)['excluded'])
    def test_incomplete_pool(self):
        self.assertFalse(certify([[1.]],[.15],[0],{1:(1,[2.])},1)['excluded'])
    def test_one_is_enough(self):
        *lst,m=self.bank
        bank=(*lst,m+.3)
        p=seq.shortlist(self.L,bank,[(0,),(0,)],[],.08)[0]
        self.assertEqual(p['slack'],0.);self.assertLess(p['delta'],.04)
