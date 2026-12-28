"""One-cell proposals across alternate token paths, without a Cartesian product.

A route needs every listed affine margin. A prompt needs any of its routes.
All prompts must hold at the same stored BF16 value. This solves only the
supplied, linearized constraints. Always decode and check retention afterward.
"""
import numpy as np

from floors.sparse import bf


def _rank(x):
    """Consecutive finite BF16 values have consecutive ranks. Both zeros map to 0."""
    bits = np.abs(x).astype(np.float32).view(np.uint32)
    mag = (bits >> 16).astype(np.int64)
    return np.where(x < 0, -mag, mag)


def _value(rank):
    bits = np.abs(rank).astype(np.uint32) << 16
    return np.copysign(bits.view(np.float32).astype(np.float64), rank)


def _events(A, m, path, w, lo, hi, aim):
    left, right = lo.copy(), hi.copy()
    for k in path:
        a = A[k]
        need = aim - m[k]
        cut = np.divide(need, a, where=a != 0, out=np.zeros_like(a))
        np.maximum(left, cut, out=left, where=a > 0)
        np.minimum(right, cut, out=right, where=a < 0)
        if need > 0:
            left[a == 0] = np.inf
    j = np.flatnonzero(left <= right)
    if not len(j):
        return None
    # Snap the absolute weight inwards. Correct cancellation if w + cut
    # rounded to a grid point on the wrong side of the requested bound.
    start = bf(w[j] + left[j], np.ceil)
    last = bf(w[j] + right[j], np.floor)
    a = _rank(start) + (start - w[j] < left[j])
    b = _rank(last) - (last - w[j] > right[j])
    good = a <= b
    if not np.any(good):
        return None
    # Pack (column, signed rank) into a sortable int64 key. The largest
    # finite rank is 32639, leaving room for the exclusive closing event.
    base = j[good].astype(np.int64) * 65536 + 32768
    return base + a[good], base + b[good] + 1


def _sweep(pairs, threshold):
    """Subranges with at least threshold votes. Combine ties before counting."""
    if len(pairs) == 1:
        return pairs[0]
    opened, closed = map(np.concatenate, zip(*pairs))
    key = np.concatenate((opened, closed))
    order = np.argsort(key)
    key = key[order]
    # Each column contributes balanced open/close pairs, so the running
    # total returns to zero before the first event of the next column.
    count = np.cumsum(np.where(order < len(opened), 1, -1))
    final = np.r_[key[1:] != key[:-1], True]
    covered = count[final] >= threshold
    transitions = key[final][np.diff(covered, prepend=False)]
    return transitions[::2], transitions[1::2]


def endpoints(A, m, groups, routes, w, lo, hi, aim):
    """Return (column indices, signed deltas) for connected feasible ranges.

    w, lo and hi follow floors.sparse.limits. The two endpoints of each
    component are its nearest and farthest moves. Emit singleton moves once.
    Skip components containing the unedited weight, as in direct_search.
    Overlapping or adjacent routes merge, so redundant interior endpoints
    from individual route combinations are intentionally omitted.

    For E feasible path/column pairs, the sweeps take O(E log E) time and
    O(E) space in addition to evaluating each path's constraints once.
    """
    A, m, w, lo, hi = [np.asarray(v, dtype=np.float64) for v in (A, m, w, lo, hi)]
    empty = np.empty(0, np.intp), np.empty(0, np.float64)
    if not len(groups) or not len(w):
        return empty
    if (w.ndim != 1 or lo.shape != w.shape or hi.shape != w.shape or m.ndim != 1
            or (m.size and A.shape != (len(m), len(w))) or not np.isfinite(aim)
            or not all(np.isfinite(v).all() for v in (A, m, w, lo, hi))):
        raise ValueError('Expected finite margin rows and matching weight columns')
    prompts = []
    for group in groups:
        pairs = [_events(A, m, routes[i], w, lo, hi, aim) for i in group]
        pairs = [p for p in pairs if p is not None]
        if not pairs:
            return empty
        prompts.append(_sweep(pairs, 1))
    start, end = _sweep(prompts, len(prompts))
    j = (start >> 16).astype(np.intp)
    left = _value((start & 65535) - 32768) - w[j]
    right = _value((end & 65535) - 32769) - w[j]
    move = (left > 0) | (right < 0)
    near = np.where(left > 0, left, right)
    far = np.where(left > 0, right, left)
    extra = move & (near != far)
    return np.r_[j[move], j[extra]], np.r_[near[move], far[extra]]
