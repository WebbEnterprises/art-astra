"""Consistency checks for saved public CPU measurements. No new inference."""
import json
from pathlib import Path
import unittest


class RankEvidence(unittest.TestCase):
    def test_independent_probes(self):
        result = json.loads((Path(__file__).resolve().parents[1]/'results/rank-probe.json').read_text())
        self.assertTrue(result['complete'])
        blocks = result['ranked_blocks']
        self.assertEqual(len(blocks), result['total'])
        other = next(i for i,b in enumerate(blocks,1) if b != blocks[0])
        self.assertEqual([t['rank'] for t in result['trials']], [1,2,3,other])
        self.assertEqual(other,24)
        self.assertEqual(len(result['guards']),8)
        for t in result['trials']:
            p=t['patch']
            self.assertEqual(p['b'],blocks[t['rank']-1])
            self.assertEqual(p['index'],p['row']*result['dim'][2]+p['col'])
            self.assertAlmostEqual(p['before']+p['delta'],p['value'])
            self.assertTrue(t['restored'])
            self.assertEqual(t['restored_value'],p['before'])
            self.assertLessEqual(abs(p['delta']),result['cap'])
            self.assertAlmostEqual(t['exposure'],abs(p['delta'])*t['activation_rms'])
            diff=[m-base['lead'] for m,base in zip(t['guard_leads'],result['guards'],strict=True)]
            self.assertAlmostEqual(t['mean_abs_change'],sum(map(abs,diff))/len(diff))
            self.assertAlmostEqual(t['worst_drop'],max(0.,-min(diff)))
            self.assertEqual(t['changed'],[])
            self.assertEqual(t['lost'],[])
            self.assertEqual(sum(t['right']),2 if t['rank']<=3 else 0)
