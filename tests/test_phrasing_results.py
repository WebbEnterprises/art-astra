"""Consistency checks on the public CPU evidence. These don't load Qwen."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))


class Evidence(unittest.TestCase):
    def test_inputs_and_alignment(self):
        terms=read('examples/phrasing.json')
        fixture=hashlib.sha256((ROOT/'examples/phrasing.json').read_bytes()).hexdigest()
        for report in ('trace','phrasing','coverage'):
            doc=read('results/'+report+'-probe.json')
            self.assertEqual(doc['revision'],read('model-lock.json')['revision'])
            self.assertEqual(doc['fixture'],fixture)
            self.assertEqual([c['term'] for c in doc['cases']],[c['term'] for c in terms])
        comp=read('results/phrasing-probe.json')
        coverage=read('results/coverage-probe.json')
        for t,c,u in zip(terms,comp['cases'],coverage['cases'],strict=True):
            self.assertTrue(c['restored'] and u['restored'])
            self.assertEqual(c['questions']['probe'],t['probe'])
            self.assertEqual(c['questions']['fit'],t['fit'])
            self.assertEqual(u['initial'],c['stock']['fit']['replies'])
            self.assertEqual(u['contrast_initial'],c['stock']['contrast']['replies'])
            for arm in [c['stock']]+c['runs']:
                for key,qs in c['questions'].items():
                    rows=arm[key]['replies']
                    self.assertEqual(len(rows),len(qs))
                    self.assertEqual(arm['score'][key],sum(r['right'] for r in rows))
                for g in arm.get('trace',[]):
                    self.assertTrue(set(g['questions'])<=set(c['questions']['fit']+c['questions']['protected']))
                    for step in g['steps']:
                        self.assertEqual(step['blocks'],24)
            for step in u['steps']:
                self.assertEqual(step['forward_passes'],1)
                self.assertLessEqual(step['backward_passes'],1)
                for x in step['tests']:
                    if x.get('accepted'):
                        self.assertGreater(x['actual'],0)
                        self.assertEqual(x['protected'],8)
                        self.assertTrue(all(r['right'] for r in x['contrast_replies']))

    def test_shared_result(self):
        c=read('results/phrasing-probe.json')['cases'][1]
        arms={a['mode']:a for a in c['runs']}
        self.assertEqual(arms['four']['net'],arms['packed']['net'])
        self.assertEqual(len(arms['four']['net']),1)
        self.assertEqual(len(arms['one']['net']),4)
        for mode in ('four','packed'):
            a=arms[mode]
            self.assertEqual(a['score']['fit'],5)
            self.assertEqual(a['protected']['replies'],c['stock']['protected']['replies'])
            self.assertEqual(a['probe']['replies'],arms['four']['probe']['replies'])

    def test_coincident_coordinates_are_independent_previews(self):
        doc=read('results/coordinate-probe.json')
        self.assertTrue(doc['diagnostic_only'])
        self.assertFalse(doc['accepted'])
        self.assertEqual(len(doc['trials']),6)
        self.assertEqual(doc['trials'][0],doc['trials'][-1])
        self.assertIsNone(doc['trials'][0]['patch'])
        for trial in doc['trials']:
            self.assertTrue(trial['restored'])
            self.assertEqual(len(trial['replies']),len(doc['questions']))
        addresses=[(t['patch']['b'],t['patch']['row'],t['patch']['col'],t['patch']['delta']>0)
                   for t in doc['trials'][1:-1]]
        self.assertEqual(addresses,[(12,510,1163,False),(12,510,1163,True),
                                    (12,548,1163,False),(12,548,1163,True)])
