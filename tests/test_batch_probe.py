"""Small causal decoder with a distinct result at every right-padded position."""
import unittest
import torch
from batch_probe import right_padded


class Toy:
    stops = {3, 4}
    stop_tok = 4

    def encode(self, question):
        return [int(c) for c in question]

    def hidden(self, ids):
        self.shapes.append(tuple(ids.shape))
        return ids.unsqueeze(-1)

    def logits_of(self, h):
        return torch.nn.functional.one_hot(h.squeeze(-1)+1, num_classes=6).float()

    class tok:
        @staticmethod
        def decode(ids):
            return ''.join(map(str, ids))


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.model = Toy()
        self.model.shapes = []

    def test_different_lengths(self):
        rows = right_padded(self.model, ['2', '120', '11', '3'])
        self.assertEqual([r['tokens'] for r in rows], [[], [1, 2], [2], []])
        self.assertTrue(all(r['stop'] for r in rows))
        self.assertEqual(self.model.shapes, [(4, 3), (2, 4), (1, 5)])

    def test_limit_and_empty(self):
        self.assertEqual(right_padded(self.model, []), [])
        self.assertEqual(right_padded(self.model, ['0'], limit=1),
                         [dict(text='1', tokens=[1], stop=False)])
