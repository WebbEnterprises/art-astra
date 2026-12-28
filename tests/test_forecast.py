"""Synthetic math checks only. No model, credentials or network."""
import unittest
import forecast_probe as probe
import torch

class Forecast(unittest.TestCase):
    def test_signed_derivative_can_change_which_token_is_weakest(self):
        g=[torch.tensor([[2.,1.],[1.,3.]])]
        x=[torch.tensor([[5.,7.],[4.,-.5]])]
        # Only row 0, column 1. Signed derivative 2*7 + 1*(-.5).
        site=dict(b=0,row=0,col=1,delta=-.04)
        margins={(0,0):.125,(1,0):.5}
        parts=[(0,1,0,.5,g,x)]
        self.assertAlmostEqual(probe.predict(margins,parts,site),-.04)
        self.assertEqual(probe.predict(margins,parts,dict(site,delta=.04)),.125)
        self.assertEqual(margins[(1,0)],.5)

    def test_selected_cases_and_others(self):
        trial=dict(predicted_leads=[-.1,-.2,.1,.2],predicted_changes=[0,1],changed=[0,2],selected_for=[0])
        self.assertEqual(probe.confusion([trial]),dict(tp=1,fp=1,tn=1,fn=1))
        self.assertEqual(probe.confusion([trial],'selected'),dict(tp=1,fp=0,tn=0,fn=0))
        self.assertEqual(probe.confusion([trial],'other'),dict(tp=0,fp=1,tn=1,fn=1))

    def test_published_counts_are_recoverable(self):
        from pathlib import Path
        import json
        root=Path(__file__).resolve().parents[1]/'results'
        for name in ('forecast','forecast-lesson'):
            doc=json.loads((root/(name+'.json')).read_text())
            self.assertTrue(doc['complete'])
            for t in doc['trials']:
                self.assertTrue(t['restored'])
                expected=[i for i,x in enumerate(t['predicted_leads']) if x<=0]
                self.assertEqual(t['predicted_changes'],expected)
                self.assertEqual(t['changed'],sorted(map(int,t['new_replies'])))
                self.assertEqual(t['lost'],sorted(int(i) for i,v in t['new_replies'].items() if not v['right']))
                for key,value in t['new_replies'].items():
                    old=doc['controls'][int(key)]
                    self.assertNotEqual((value['tokens'],value['stop']),(old['tokens'],old['stop']))
            self.assertEqual(probe.confusion(doc['trials']),doc['counts'].get('all',doc['counts']))
