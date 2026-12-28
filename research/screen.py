"""Final-block rival screening for a bias-free head after RMSNorm.

Use the actual rounded deltas relative to a frozen snapshot. Inputs may be
NumPy or CPU torch tensors. Floating certificates need separate validation.
Never use this screen to bypass the external bench mark or final check.
"""
import numpy as np


def _arr(x, dtype=None):
    if hasattr(x, "detach"):
        x = x.detach()
        if str(x.dtype) == "torch.bfloat16":
            x = x.float()
        x = x.cpu().numpy()
    return np.asarray(x, dtype=dtype)


class Screen:
    def __init__(self, h, head, gamma=None, k=16, chunk=16, guard=None):
        """h: unnormalized residual [positions, width], head [vocab, width].
        gamma: the effective scale, 1 + norm.weight for Qwen3.5. Costs
        one complete head evaluation plus column extrema at cache build.
        Pass a nonnegative guard in unnormalized logit units."""
        u = self.head = _arr(head)
        if u.ndim != 2 or u.dtype not in (np.float32, np.float64):
            raise ValueError("Use FP32 or FP64 readout")
        v, d = u.shape
        if not 1 <= k < v or chunk < 1:
            raise ValueError("Require 1 <= k < vocabulary and chunk >= 1")
        self.k, self.chunk = k, chunk
        self.h = _arr(h, u.dtype).copy()
        if self.h.ndim != 2 or self.h.shape[1] != d:
            raise ValueError("Residual shape mismatch")
        self.gamma = np.ones(d, u.dtype) if gamma is None else _arr(gamma, u.dtype).copy()
        if self.gamma.shape != (d,):
            raise ValueError("Scale shape mismatch")
        self.z = self.h * self.gamma
        self.hi = u.max(axis=0)
        self.lo = u.min(axis=0)
        if not (np.isfinite(self.hi).all() and np.isfinite(self.lo).all() and np.isfinite(self.z).all()):
            raise ValueError("Nonfinite head or residual")
        self.guard = (1e-4 if u.dtype == np.float32 else 1e-10) if guard is None else float(guard)
        if self.guard < 0 or not np.isfinite(self.guard):
            raise ValueError("Guard must be nonnegative and finite")
        self.ids = np.empty((len(self.h), k), np.int64)
        self.scores = np.empty((len(self.h), k), u.dtype)
        self.cut = np.empty(len(self.h), u.dtype)
        self.owners = np.arange(len(self.h))
        self.desired = None
        for i in range(0, len(self.h), chunk):
            z = self.z[i:i+chunk]
            scores = z @ u.T
            ii = np.argpartition(-scores, k, axis=1)[:, :k+1]
            rank = np.argsort(-np.take_along_axis(scores, ii, axis=1), axis=1)
            idx = np.take_along_axis(ii, rank, axis=1)
            self.ids[i:i+chunk] = idx[:, :-1]
            self.scores[i:i+chunk] = np.take_along_axis(scores, idx[:, :-1], axis=1)
            self.cut[i:i+chunk] = np.take_along_axis(scores, idx[:, -1:], axis=1)[:, 0]
        self.winners = self.ids[:, 0].copy()
        tie = self.scores[:, 0] <= (self.scores[:, 1] if k > 1 else self.cut)
        if tie.any():
            self.winners[tie] = self._full(self.z[tie])

    def _full(self, z):
        r = np.empty(len(z), np.int64)
        for a in range(0, len(z), self.chunk):
            r[a:a+self.chunk] = (z[a:a+self.chunk] @ self.head.T).argmax(axis=1)
        return r

    def shift(self, x, out_idx, in_idx, dw):
        x = _arr(x, self.h.dtype)
        out, inp = (_arr(a, np.int64).reshape(-1) for a in (out_idx, in_idx))
        d = _arr(dw, self.h.dtype).reshape(-1)
        if x.ndim != 2 or len(x) != len(self.h) or not len(d) == len(out) == len(inp):
            raise ValueError("Inconsistent activations or edit shape")
        if (out < 0).any() or (inp < 0).any() or (out >= self.h.shape[1]).any() or (inp >= x.shape[1]).any():
            raise ValueError("Invalid edit index")
        rows, inv = np.unique(out, return_inverse=True)
        delta = np.zeros((len(x), len(rows)), dtype=x.dtype)
        # Entries sharing an output coordinate add before evaluating the bound.
        np.add.at(delta.T, inv, x.T[inp] * d[:, None])
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite residual shift")
        return rows, delta

    def predict(self, x, out_idx, in_idx, dw, fallback=True):
        """Return winning IDs and indicator of positions resolved by screen.
        With fallback=False an unresolved token has ID -1. Compare against
        self.winners to find *token* deviations, then regrade by meaning."""
        rows, dh = self.shift(x, out_idx, in_idx, dw)
        dz = dh * self.gamma[rows]
        upper = self.cut + np.maximum(dz * self.hi[rows], dz * self.lo[rows]).sum(axis=1)
        tiny_head = self.head[self.ids[:, :, None], rows]
        scores = self.scores + np.einsum('nkr,nr->nk', tiny_head, dz)
        ix = scores.argmax(axis=1)
        ii = np.arange(len(scores))
        best = scores[ii, ix]
        out = self.ids[ii, ix].copy()
        scores[ii, ix] = -np.inf
        clear = best > np.maximum(upper, scores.max(axis=1)) + self.guard
        if fallback and (~clear).any():
            h = self.h[~clear].copy()
            h[:, rows] += dh[~clear]
            out[~clear] = self._full(h * self.gamma)
        else:
            out[~clear] = -1
        return out, clear


def capture_qwen(L, rows):
    """Collect inputs before down_proj and before final RMSNorm, including
    the position predicting stop. Sources are plain bench records. No edits."""
    import torch
    if L.nb != 24 or L.head_b is not None or L.softcap or L.model.training:
        raise ValueError("Expected eval-mode 24-layer Qwen 3.5 with a bias-free ordinary head")
    norm = L.dec.norm
    if type(norm).__name__ != "Qwen3_5RMSNorm" or L.head_w.dtype != torch.float32:
        raise ValueError("Requires Duet Learner running the Qwen3.5 FP32 path")
    grouped = {}
    for n, row in enumerate(rows):
        p = list(L.encode(row["q"]))
        y = [int(t) for t in row["tokens"]]
        if any(t in L.stops for t in y):
            raise ValueError("Store targets without stop tokens")
        grouped.setdefault(len(p) + len(y), []).append((n, p+y, len(p)-1, y+[L.stop_tok]))
    if not grouped:
        raise ValueError("Expected at least one row")
    saved, out = {}, [None] * len(rows)
    def cache(name):
        def tap(_, inp):
            saved[name] = inp[0].detach()
        return tap
    hooks = [L.dp(23).register_forward_pre_hook(cache("x")), norm.register_forward_pre_hook(cache("h"))]
    try:
        with torch.no_grad():
            for group in grouped.values():
                for start in range(0, len(group), 16):
                    sub = group[start:start+16]
                    saved.clear()
                    L.hidden(torch.tensor([g[1] for g in sub], dtype=torch.long))
                    for j, (n, _, a, y) in enumerate(sub):
                        out[n] = (saved["h"][j, a:].clone(), saved["x"][j, a:].clone(),
                                  np.full(len(y), n, dtype=np.int64), np.asarray(y, np.int64))
    finally:
        for hook in hooks:
            hook.remove()
    h, x, owners, desired = zip(*out)
    return (torch.cat(h).numpy(), torch.cat(x).numpy(), np.concatenate(owners), np.concatenate(desired))


def qwen_rows(L, rows, k=16, **kw):
    """Build a reusable readout cache from stock or post-LoRA Duet Learner."""
    h, x, owners, desired = capture_qwen(L, rows)
    s = Screen(h, L.head_w, 1 + L.dec.norm.weight.detach().float(), k=k, **kw)
    s.owners, s.desired = owners, desired
    return s, x
