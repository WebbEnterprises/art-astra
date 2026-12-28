import unittest, sys
import run, torch, numpy as np
from arms import precision as P
from floors import pairs,sparse
from boundary import singles

class TestPolicy(unittest.TestCase):
    def test_scalar_interval(self):
        w=np.zeros(3)
        l,h=sparse.limits(w,.08)
        p=dict(ix=torch.arange(3),A=np.array([[1.,1.,-1.],[.1,-1.,1.]]),need=np.array([.05,-.01]),cost=np.ones(3),w=w,lo=l,hi=h)
        i,d=P.fit(p)
        self.assertEqual(i.tolist(),[0])
        self.assertLessEqual(float(abs(d[0])),.08)
        self.assertTrue((p["A"][:,i.numpy()]@d.double().numpy()>=p['need']).all())
    def test_grid_pair(self):
        r=pairs.solve_linear(np.zeros(2),np.eye(2),np.array([.03,.07]))
        self.assertTrue(r['ok']);self.assertEqual(len(r['index']),2)
        self.assertTrue((np.array(r['value'])>=[.03,.07]).all())
    def test_exclude(self):
        r=pairs.solve_linear(np.zeros(2),np.ones((1,2)),np.array([.16]))
        self.assertFalse(r['ok'])  # largest BF16 increment below 0.08
    def test_review(self):
        r=P.review_plan(dict(k=8,block=2,out=[1,4]),range(24))
        self.assertEqual(r['budget'],7);self.assertNotIn(2,r['other_spots'])
        self.assertEqual(len(r['other_spots']),23);self.assertEqual(r['moved'],[1,4])
        self.assertFalse(P.review_plan(dict(k=1,block=2,out=[3]),[2,4])['same_spot'])
    def test_full_interval(self):
        w=torch.zeros(2,3)
        rec,v=singles(w,[(torch.tensor([1.,0]),torch.tensor([1.,0.,-1.]),.04),
                         (torch.tensor([1.,0]),torch.tensor([-1.,0.,-1.]),.02)])
        self.assertEqual(len(v),1);self.assertEqual(v[0][1],2)
    def test_trial(self):
        class Mock:
            layer=torch.nn.Linear(3,2,bias=False)
            def dp(self,b):return self.layer
            def round_w(self,v):return v.bfloat16().float()
        L=Mock();L.layer.weight.data.zero_();p=torch.tensor([2]),torch.tensor([.0625])
        try:
            with P.trial(L,1,p):
                self.assertAlmostEqual(float(L.layer.weight.data[0,2]),.0625)
                raise RuntimeError('intentional')
        except RuntimeError:pass
        self.assertTrue((L.layer.weight.data==0).all())
        P.commit(L,1,p);self.assertEqual(float(L.layer.weight.data.sum()),.0625)

class TestLiveReview(unittest.TestCase):
    def test_compare_both_and_retain_record(self):
        from arms.adaptive import inspect_patch
        class L:
            nb=24
            layer=torch.nn.Linear(3,1,bias=False)
            def dp(self,b):return self.layer
            def round_w(self,v):return v.bfloat16().float()
        model=L(); w=model.layer.weight.data;w.zero_()
        def verify():return bool(w[0,2]),[3] if w[0,0] else []
        r=inspect_patch(model,12,(torch.tensor([0,2]),torch.tensor([.015625,-.03125])),verify)
        self.assertEqual(r['best']['index'],[2]);self.assertEqual(len(r['trials']),3)
        self.assertEqual(r['reviews'][0]['budget'],1)
        self.assertTrue((w==0).all())
