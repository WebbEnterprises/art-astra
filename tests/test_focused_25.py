"""Check recorded public-practice evidence without loading the model."""
from itertools import combinations
import json
from pathlib import Path
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text())


class FocusedPractice(unittest.TestCase):
    def setUp(self):
        self.data = read('results/focus-25.json')
        self.cases = self.data['cases']
        self.controls = len(read('examples/lesson.json')['protect'])

    def test_start_and_practice(self):
        model = read('model-lock.json')
        self.assertEqual(model['revision'], self.data['checkpoint'])
        self.assertIn(self.data['weights_sha256'], model['sha256'].values())
        public = {q: idea['term'] for idea in read('examples/phrasing.json') for q in idea['fit']}
        self.assertEqual(len(self.cases), 7)
        self.assertEqual(len({c['prompt'] for c in self.cases}), 7)
        for c in self.cases:
            self.assertEqual(public[c['prompt']], c['target'])
        self.assertEqual(sum(c['passes'][0]['correct'] for c in self.cases), 5)
        self.assertEqual(sum(c['passes'][-1]['correct'] for c in self.cases), 6)

    def test_bounds_block_order_and_bf16(self):
        self.assertEqual(self.controls, 8)
        for c in self.cases:
            for attempt, result in enumerate(c['passes'], 1):
                self.assertEqual(attempt, result['attempt'])
                self.assertEqual(self.controls, result['protected_held'])
                changes = result['changes']
                self.assertEqual(bool(changes), result['correct'])
                self.assertEqual(result['answer'].strip(), c['target'] if changes else c['before'].strip())
                self.assertLessEqual(len(changes), 3)
                blocks = {x['block'] for x in changes}
                self.assertEqual(len(changes), len(blocks))
                self.assertCountEqual(blocks, result['search'].get('selected', []))
                for x in changes:
                    for key, limit in (('block', 24), ('row', 1024), ('column', 3584)):
                        self.assertIn(x[key], range(limit))
                    self.assertEqual(x['after'] - x['before'], x['delta'])
                    self.assertTrue(0 < abs(x['delta']) <= self.data['cap'])
                    for v in (x['before'], x['after']):
                        bits = struct.pack('>f', v)
                        self.assertEqual(bits[2:], bytes(2))
                        self.assertEqual(struct.unpack('>f', bits)[0], v)

    def test_clean_subsets_of_first_sweep_winners(self):
        sizes = []
        for c in self.cases:
            blocks = sorted(x['block'] for x in c['passes'][0]['changes'])
            if len(blocks) < 2:
                continue
            sizes.append(len(blocks))
            expected = [s for n in range(1, len(blocks)) for s in combinations(blocks, n)]
            self.assertCountEqual([tuple(t['blocks']) for t in c['clean_subsets']], expected)
            for t in c['clean_subsets']:
                self.assertFalse(t['hit'])
                self.assertEqual(t['held'], self.controls)
                self.assertEqual(t['text'].strip(), 'Tibia')
        self.assertCountEqual(sizes, [2, 3])

    def test_review_control_is_separate_and_reuses_a_coordinate(self):
        review = self.data['review_control']
        lesson = next(c for c in self.cases if c['prompt'] == review['prompt'])
        self.assertFalse(lesson['passes'][-1]['correct'])
        result = review['measured']
        self.assertTrue(result['hit'])
        self.assertEqual(result['held'], self.controls)
        controls = read('examples/lesson.json')['protect']
        i = next(i for i, x in enumerate(controls) if x['q'] == review['question'])
        self.assertEqual(result['all_replies'][i]['text'], review['approved_reply'])
        self.assertTrue(all(r['stop'] and r['hit'] for r in result['all_replies']))
        self.assertEqual(review['search']['selected'], [12, 21])
        def cell(x):
            return (x['block'], x['row'], x['column'], x['before'])
        earlier = {cell(x) for c in self.cases for t in c['passes'] for x in t['changes']}
        self.assertEqual(earlier.intersection(map(cell, review['changes'])),
                         {(21, 952, 3241, -0.00665283203125)})
