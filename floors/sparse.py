"""Propose sparse BF16 repairs for signed linear margin inequalities.

This is a solver on supplied factors. Earlier blocks require actual nonlinear
verification. It does not commit any model changes or know about watch data.
"""
import numpy as np
from scipy.optimize import linprog


def array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if str(x.dtype) == "torch.bfloat16":
            x = x.float()
        x = x.numpy()
    return np.asarray(x, dtype=np.float64)


def bf(a, mode=np.rint):
    """Round to a BF16 grid point in float64. Inputs must be in model range."""
    a = array(a)
    step = np.ldexp(1., np.maximum(np.frexp(a)[1] - 8, -133))
    return mode(a / step) * step


def limits(w, cap):
    """Return legal signed endpoint changes, negative then positive."""
    if not np.isfinite(cap) or cap <= 0 or not np.isfinite(w).all():
        raise ValueError("finite weights and positive finite cap required")
    if np.abs(w).max(initial=0) + cap >= 2**126:
        raise ValueError("weights out of the model range supported by this solver")
    if not np.array_equal(w, bf(w)):
        raise ValueError("start from weights that are already BF16 representable")
    lo = bf(w - cap, np.ceil) - w
    hi = bf(w + cap, np.floor) - w
    bad = lo < -cap
    lo[bad] = bf(np.nextafter(w[bad] - cap, np.inf), np.ceil) - w[bad]
    bad = hi > cap
    hi[bad] = bf(np.nextafter(w[bad] + cap, -np.inf), np.floor) - w[bad]
    return lo, hi


def factors(W, rows):
    data = []
    for g, x, c in rows:
        g, x = np.atleast_2d(array(g)), np.atleast_2d(array(x))
        if (g.ndim != 2 or x.ndim != 2 or len(g) != len(x) or
                (g.shape[1], x.shape[1]) != W.shape):
            raise ValueError("row shape mismatch")
        if not (np.isfinite(g).all() and np.isfinite(x).all() and np.isfinite(float(c))):
            raise ValueError("non-finite row")
        nz = np.any(g != 0, axis=1)
        data.append((g[nz], x[nz], float(c)))
    return data


def columns(data, index, width):
    i, j = np.divmod(index, width)
    return np.array([np.einsum("ti,ti->i", g[:, i], x[:, j]) for g, x, _ in data])


def pooled(data, y):
    # A single pooled d_out × d_in matrix, never a matrix per constraint.
    active = [(g * p, x) for (g, x, _), p in zip(data, y) if p > 0]
    return (np.vstack([g for g, _ in active]).T @ np.vstack([x for _, x in active])).ravel()


def count_floor(benefit, rhs, guard):
    """Least k whose k largest legal gains reach rhs. n+1 means impossible."""
    n = benefit.size
    if rhs <= 0:
        return 0
    k = min(n, 128)
    while True:
        top = np.partition(benefit, n-k)[n-k:] if k < n else benefit
        if k == n or top.sum() + k * guard >= rhs:
            s = np.cumsum(np.sort(top)[::-1] + guard)
            return int(np.searchsorted(s, rhs) + 1)
        k = min(n, 2*k)


def exact_check(W, rows, y, cap=0.08):
    """Exact-rational lower bound on tiny inputs, including endpoint choices.

    Cost scales as len(W.flat) × number of factor positions. Deliberately
    unsuited for the full Qwen matrix. For one signed direction, only the
    farthest legally representable weight is relevant.
    """
    from fractions import Fraction as F
    W = array(W)
    data = factors(W, rows)
    if len(y) != len(data) or any(p < 0 for p in y):
        raise ValueError("the witness requires one nonnegative multiplier per row")
    lo, hi = limits(W, cap)
    def q(v):
        return F.from_float(float(v))
    rhs = sum(q(p)*q(c) for p, (_, _, c) in zip(y, data))
    benefits = []
    for (i,j), w in np.ndenumerate(W):
        z = sum(q(p)*sum(q(a)*q(b) for a,b in zip(g[:,i],x[:,j]))
                for p,(g,x,_) in zip(y, data))
        # Verify each endpoint is legal and its adjacent outward neighbor is not.
        for d, sign in ((lo[i,j], -1), (hi[i,j], 1)):
            a = float(w+d)
            nxt = bf(np.nextafter(a, np.inf * sign), np.ceil if sign > 0 else np.floor)
            if not (q(a) - q(w) == q(d) and abs(q(d)) <= q(cap)
                    and q(bf(a)) == q(a) and abs(q(nxt) - q(w)) > q(cap)):
                raise ValueError("unverified grid endpoint")
        benefits.append(max(z*q(lo[i,j]), z*q(hi[i,j])))
    if rhs <= 0:
        return 0
    for k,b in enumerate(sorted(benefits, reverse=True), 1):
        rhs -= b
        if rhs <= 0:
            return k
    return W.size+1


def master(A, c, lo, hi, costs):
    """Solve restricted signed LP. If needed, phase I prices infeasibility."""
    n = A.shape[1]
    M = np.hstack([A*hi, A*lo])
    opt = dict(method="highs-ds", options=dict(primal_feasibility_tolerance=1e-9,
                                               dual_feasibility_tolerance=1e-9))
    res = linprog(np.tile(costs, 2), -M, -c, bounds=(0.,1.), **opt)
    if res.success:
        d = hi*res.x[:n] + lo*res.x[n:]
        return d, np.maximum(0., -res.ineqlin.marginals), float(res.fun)
    aux = linprog(np.r_[np.zeros(2*n), 1.], np.column_stack([-M,-np.ones(len(c))]),
                  -c, bounds=[(0.,1.)]*(2*n)+[(0.,None)], **opt)
    if not aux.success:
        raise RuntimeError("LP failed: " + aux.message)
    return None, np.maximum(0., -aux.ineqlin.marginals), None


def on_grid(A,c,w,lo,hi,d, pad=8):
    """Search uncommitted candidates. Only the final candidate can be kept."""
    snap = lambda a, how=np.rint: np.clip(bf(w+a, how)-w,lo,hi)
    ix = np.flatnonzero(abs(d)>1e-12)
    near = snap(d)
    gap = c-A@near
    initial = float(np.maximum(gap,0.).sum())
    best, deficit = near, initial
    def result():
        return best, initial, deficit, near
    if deficit == 0:
        return result()
    # Exhaustively round the small set of free LP variables if inexpensive.
    a, b = snap(d, np.floor), snap(d, np.ceil)
    free = np.flatnonzero((a != b) & (abs(d)>1e-12))
    if 0 < len(free) <= 12:
        bits = (np.arange(1<<len(free))[:,None] >> np.arange(len(free))) & 1
        ds = np.where(bits, b[free], a[free])
        losses = np.maximum(gap[:,None]-A[:,free]@(ds-near[free]).T,0.).sum(axis=0)
        j = losses.argmin()
        cand = near.copy()
        cand[free] = ds[j]
        loss = float(np.maximum(c-A@cand,0.).sum())
        if loss < deficit:
            best, deficit = cand, loss
        if deficit == 0:
            return result()
    # Stay on support, then add coordinates that serve residual deficits.
    v = A.T @ np.maximum(c-A@best,0.)
    gain = np.maximum(v*lo, v*hi)
    add = np.setdiff1d(np.argsort(-gain), ix, assume_unique=True)
    for extra in sorted({0, min(1,pad), min(2,pad), min(4,pad), pad}):
        z = np.r_[ix, add[:extra]]
        if not len(z):
            continue
        B = A[:,z]
        # Find an interior point. Interpolate toward it by the smallest
        # tested fraction to avoid gratuitous changes on ancillary weights.
        res = linprog(np.r_[np.zeros(len(z)), -1.],
                      np.column_stack([-B,np.ones(len(c))]), -c,
                      bounds=[*zip(lo[z],hi[z]), (None,None)], method="highs-ds")
        if not res.success or res.x[-1] <= 0:
            continue
        for frac in (.002, .01, .05, .25, 1.):
            a0 = d.copy()
            a0[z] += frac * (res.x[:-1]-d[z])
            cand = snap(a0)
            loss = float(np.maximum(c-A@cand,0.).sum())
            if loss < deficit:
                best, deficit = cand, loss
            if deficit == 0:
                return result()
    return result()


def solve(W, rows, cap=0.08, rounds=8, batch=128, costs=None, pad=8):
    """rows=[(g[P,out],x[P,in],need)] with sum_p g[p] @ D @ x[p] >= need.

    W can be torch or numpy and must be BF16-valued. Return flat indices
    and actual increments. No mutation. A false ok is not an impossibility
    claim. A lower bound > W.size indicates numerical infeasibility.
    Positive optional costs are input-neuron prices. The lower bound is
    still for the unweighted count. See README for precise scope.
    """
    W = array(W)
    if W.ndim != 2 or W.size == 0 or min(rounds,batch) < 1 or pad < 0:
        raise ValueError("nonempty matrix, positive rounds/batch and nonnegative pad required")
    w = W.ravel()
    data = factors(W,rows)
    c = np.array([r[2] for r in data])
    costs = np.ones(W.shape[1]) if costs is None else array(costs)
    if costs.shape!=(W.shape[1],) or np.any(costs<=0) or not np.isfinite(costs).all():
        raise ValueError("one finite positive cost per input required")
    cur = np.empty(0,dtype=np.int64)
    out = dict(index=cur, delta=np.empty(0), lower=0, ok=bool(np.all(c<=0)),
               gap=float(c.max(initial=0)), steps=0, witness=np.zeros(len(c)),
               pool=0, lp=None, priced=False, nearest_deficit=None, deficit=None)
    if out["ok"]:
        return out
    lo, hi = limits(w,cap)
    y = c.clip(min=0)
    y = y/y.sum()
    A = np.empty((len(data),0))
    d = None
    for it in range(rounds+1):
        if y.sum() == 0:
            break
        z = pooled(data,y)
        b = np.maximum(z*lo, z*hi)
        # Conservative guard against normal FP64 summation error.
        # Exact rational checking on tiny inputs is separate.
        s = sum(len(g) for g,x,k in data)
        scale = sum(p*float(np.abs(g).max(initial=0))*float(np.abs(x).max(initial=0))*len(g)
                    for p,(g,x,_) in zip(y,data))
        eps = 16*np.finfo(float).eps*(s+len(data)+4)
        k = count_floor(b,float(y@c)-eps*float(y@np.abs(c)),eps*cap*scale)
        if k > out["lower"]:
            out.update(lower=k,witness=y.copy())
        b[cur] = -np.inf
        b.reshape(W.shape)[:] /= costs
        threshold = 0 if d is None else 1.+1e-8
        if b.max() <= threshold:
            out["priced"] = d is not None
            break
        if it == rounds:
            break
        m = min(batch,len(b))
        take = np.argpartition(b,-m)[-m:]
        take = take[b[take] > threshold]
        cur = np.r_[cur,take]
        A = np.hstack([A,columns(data,take,W.shape[1])])
        d,y,value = master(A,c,lo[cur],hi[cur],costs[cur % W.shape[1]])
        out.update(steps=it+1,lp=value,pool=len(cur))
    if d is None:
        return out
    chosen, first, last, near = on_grid(A,c,w[cur],lo[cur],hi[cur],d,pad)
    active = chosen != 0
    gap = float((c-A@chosen).max(initial=0))
    out.update(index=cur[active],delta=chosen[active],gap=gap,ok=gap==0,
               nearest_deficit=first,deficit=last,nearest_k=int(np.count_nonzero(near)),
               continuous_k=int((abs(d)>1e-12).sum()))
    return out


def last_row(h,x,head_right,head_rival,norm_weight,epsilon=1e-6,reference_margin=0.):
    """Qwen3.5 post-last-block, pre-RMSNorm residual h, down-proj input x.

    Positive reference_margin uses the BASE denominator, a proxy. Set zero
    for the exact pairwise non-loss condition, then check ties explicitly.
    """
    h = array(h)
    v = (array(head_right)-array(head_rival))*(1.+array(norm_weight))
    need = float(reference_margin*np.sqrt(h@h/len(h)+epsilon)-v@h)
    return v, array(x), need


def duet_rows(tiny, margin=.3, rivals=2):
    """Adapter for the trainer's cached linearized target rows only."""
    return [(g,x,float(margin-m)) for g,x,m,key in tiny._start(rivals)]
