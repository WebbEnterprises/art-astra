"""Replay a small slice of the 2.5 column search on public practice data."""
import json
from pathlib import Path
import unittest
import numpy as np
from floors.sparse import bf, limits
from route_intervals import endpoints


def proposals(doc):
    rows = doc["row_ids"]
    A = np.asarray(doc["slopes"], dtype=np.float64)
    m = np.asarray(doc["leads"], dtype=np.float64)
    w = np.asarray(doc["before"], dtype=np.float64)
    if len(set(rows)) != len(rows) or doc["parent_row"] in rows or len(rows) != len(w):
        raise ValueError("The active parent row must be excluded")
    if A.shape != (len(m), len(w)) or not np.array_equal(w, bf(w)):
        raise ValueError("Expected one BF16 weight per column of the slope matrix")
    js, ds = endpoints(A, m, doc["groups"], doc["routes"], w,
                       *limits(w, doc["cap"]), doc["aim"])
    result = []
    for j, d in zip(js, ds, strict=True):
        leads = m + A[:, j] * d
        paths = [min((leads[k] for k in path), default=.4) for path in doc["routes"]]
        bound = min(max(paths[i] for i in group) for group in doc["groups"])
        if bound >= doc["aim"] - 1.e-7 and 0 < abs(d) <= doc["cap"]:
            result.append([rows[j], float(d)])
    return sorted(result)


class ColumnReplay(unittest.TestCase):
    def setUp(self):
        self.trace = json.loads(Path(__file__).with_name('column_25.json').read_text())

    def test_recorded_endpoints(self):
        doc = self.trace
        actual = proposals(doc)
        self.assertEqual(actual, doc["expected"])
        self.assertEqual(len(actual), 6)
        best = min(actual, key=lambda p: abs(p[1]))
        self.assertEqual(best, [130, -.0182647705078125])
        for row, delta in actual:
            value = doc["before"][doc["row_ids"].index(row)] + delta
            self.assertEqual(float(bf(value)), value)

    def test_parent_must_be_excluded(self):
        doc = self.trace
        doc["row_ids"][0] = doc["parent_row"]
        with self.assertRaises(ValueError):
            proposals(doc)

    def test_no_solution_for_immovable_missed_path(self):
        doc = self.trace
        doc["slopes"] = np.zeros_like(doc["slopes"]).tolist()
        self.assertEqual(proposals(doc), [])


if __name__ == "__main__":
    unittest.main()
