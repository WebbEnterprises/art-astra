"""Exhaustive BF16 checks of the affine proposal step. No learned model."""
import unittest
import numpy as np
from floors.sparse import limits
from route_intervals import endpoints

# Construct all finite BF16 numbers independently from their binary fields.
_magnitude = (np.arange(0x7f80, dtype=np.uint32) << 16).view(np.float32).astype(float)
_GRID = np.r_[-_magnitude[:0:-1], _magnitude]


def brute(A, m, groups, routes, w, cap, aim):
    result = []
    for j, weight in enumerate(w):
        start, end = _GRID.searchsorted(weight-cap), _GRID.searchsorted(weight+cap, side='right')
        d = _GRID[start:end] - weight
        passes = (A[:, j, None] * d + m[:, None]) >= aim
        feasible = np.ones(d.size, bool)
        for group in groups:
            some = np.zeros(d.size, bool)
            for path in group:
                some |= passes[routes[path]].all(axis=0)
            feasible &= some
        runs = np.flatnonzero(np.diff(np.r_[False, feasible, False])).reshape(-1, 2)
        for a, b in runs:
            if d[a] <= 0 <= d[b-1]:
                continue
            for v in sorted({d[a], d[b-1]}):
                result.append((j, v))
    return result


class TestRouteIntervals(unittest.TestCase):
    def check(self, A, m, groups, routes, w, cap=.078125, aim=.03125):
        A, m, w = [np.asarray(v, float) for v in (A, m, w)]
        j, d = endpoints(A, m, groups, routes, w, *limits(w, cap), aim)
        self.assertEqual(sorted(zip(j, d, strict=True)), brute(A, m, groups, routes, w, cap, aim))
        return sorted(d.tolist())

    def test_random_grid_oracle(self):
        rng = np.random.default_rng(984251)
        for _ in range(100):
            w = rng.choice([-.5, -.25, .25, .5, 1.], size=9)
            A = rng.integers(-4, 5, (16, len(w)))
            A[rng.random(A.shape) < .25] = 0
            m = rng.integers(-16, 24, len(A)) / 256
            routes = [rng.choice(len(A), size=rng.integers(0, 4), replace=False).tolist()
                      for _ in range(10)]
            groups = [rng.choice(10, size=rng.integers(1, 4), replace=False).tolist()
                      for _ in range(rng.integers(1, 6))]
            self.check(A, m, groups, routes, w)

    def test_disjoint_routes_and_duplicate_votes(self):
        # The two copies of the positive route cannot outvote a rival prompt.
        A = [[1], [-1], [0]]
        m = [0, 0, 0]
        routes = [[0], [1], [2]]
        self.assertEqual(self.check(A, m, [[0, 1]], routes, [0]),
                         [-.078125, -.03125, .03125, .078125])
        self.assertEqual(self.check(A, m, [[0, 0, 1], [1]], routes, [0]), [-.078125, -.03125])
        self.assertEqual(self.check(A, m, [[0, 0], [2]], routes, [0]), [])

    def test_neighboring_values_merge_and_singletons_once(self):
        # Consecutive BF16 grid points at positive weights near 1.
        unit = 1/128
        A = [[1], [-1]] * 3
        m = [-x*unit for x in [1, -1, 2, -2, 5, -5]]
        routes = [[0, 1], [2, 3], [4, 5]]
        d = self.check(A, m, [[0, 1, 2]], routes, [1], aim=0)
        self.assertEqual(d, [unit, 2*unit, 5*unit])

    def test_zero_slopes_and_empty_paths(self):
        self.assertEqual(self.check([[0]], [0], [[0], [1]], [[0], []], [.25]), [])
        self.assertEqual(self.check([[1]], [0], [[0], [1]], [[0], []], [.25]), [.03125, .078125])
        self.assertEqual(self.check([[1]], [0], [[0], []], [[0]], [.25]), [])
        self.assertEqual(self.check(np.empty((0, 2)), [], [[0]], [[]], [.25, -.25]), [])
        self.assertEqual(self.check(np.empty((1, 0)), [0], [[0]], [[0]], []), [])

    def test_cancellation_and_nonfinite(self):
        self.assertEqual(self.check([[1]], [0], [[0]], [[0]], [1], aim=1e-20),
                         [1/128, .078125])
        with self.assertRaises(ValueError):
            endpoints([[np.nan]], [0], [[0]], [[0]], [1], [-.1], [.1], 0)

    def test_large_alternative_count(self):
        # 2**40 choices but just 80 route intervals.
        self.assertEqual(self.check([[1], [-1]], [0, 0], [[0, 1]] * 40, [[0], [1]], [.25]),
                         [-.078125, -.03125, .03125, .078125])


if __name__ == '__main__':
    unittest.main()
