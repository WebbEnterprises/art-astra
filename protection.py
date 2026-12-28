"""Optional local exposure tie-breaker. Always run real retention checks."""
from contextlib import ExitStack
from math import isfinite
import torch

_MAX_ROWS = 32
_MAX_WIDTH = 160
_MAX_PADDED = 1024


def _spread(rows, n):
    """Deterministically spread a bounded sample across the supplied list."""
    if n >= len(rows):
        return rows
    if n <= 0:
        return []
    if n == 1:
        return [rows[len(rows)//2]]
    return [rows[(len(rows)-1)*i//(n-1)] for i in range(n)]


class Exposure:
    """Read one immutable CPU parent. Rebuild after any committed change.

    Inputs are protected bench.ask records, never the monitor set. Pass a
    batch-compatible evaluation-mode decoder with its usual prompt suffix.
    """
    def __init__(self, L, held, limit=32):
        if not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        self.total = len(held)
        self.n = self.padded_tokens = 0
        self.rms, self.peak = {}, {}
        seqs = []
        for row in _spread(held, min(limit, _MAX_ROWS)):
            prompt = list(L.encode(row["q"]))
            if not prompt:
                raise ValueError("empty prompt")
            if len(prompt) + len(row["tokens"]) > _MAX_WIDTH:
                continue  # do not truncate an answer or change its prefix
            seqs.append((prompt + list(row["tokens"]), len(prompt)-1))
        if not seqs:
            return
        width = max(len(s) for s, _ in seqs)
        seqs = _spread(seqs, _MAX_PADDED // width)
        self.n = len(seqs)
        self.padded_tokens = width * self.n
        self.width = L.d_in
        ids = torch.tensor([s + [s[-1]]*(width-len(s)) for s,_ in seqs], dtype=torch.long)
        weights = torch.zeros((self.n,width), dtype=torch.float32)
        for j,(s,first) in enumerate(seqs):
            weights[j,:first] = 1.
            weights[j,first:len(s)] = 4.  # includes prediction of final stop
        weights /= weights.sum(dim=1, keepdim=True) * self.n
        valid = weights.bool().unsqueeze(-1)

        def hook(b):
            def take(_module, args):
                if b in self.rms or tuple(args[0].shape) != (self.n,width,self.width):
                    raise ValueError("expected one [batch, time, inputs] activation per block")
                # abs() allocates a temporary, so the following in-place work
                # cannot affect the actual tensor flowing through the model.
                a = args[0].detach().float().abs()
                a.masked_fill_(~valid,0.)
                self.peak[b] = a.amax(dim=(0,1))
                self.rms[b] = (weights.flatten() @ a.square_().reshape(-1,self.width)).sqrt()
            return take

        with torch.no_grad(), ExitStack() as stack:
            for b in range(L.nb):
                handle = L.dp(b).register_forward_pre_hook(hook(b))
                stack.callback(handle.remove)
            L.hidden(ids)
        if len(self.rms) != L.nb or not all(
                torch.isfinite(self.rms[b]).all() and torch.isfinite(self.peak[b]).all()
                for b in range(L.nb)):
            raise ValueError("missing or nonfinite protected-row measurements")

    def rank(self, options, slack=.10):
        """Reorder only the leading band. No candidate is discarded."""
        if not isfinite(slack) or slack < 0:
            raise ValueError("slack must be nonnegative and finite")
        out = [dict(e,patch=dict(e["patch"])) for e in options]
        if not out or not self.n:
            return out
        for e in out:
            p = e["patch"]
            b = int(p["b"])
            col = int(p["col"]) if "col" in p else int(p["index"]) % self.width
            if b not in self.rms or not 0 <= col < self.width:
                raise ValueError("invalid block or column")
            if "index" in p and int(p["index"]) % self.width != col:
                raise ValueError("column disagrees with flat index")
            d = abs(float(p["delta"]))
            if not isfinite(d):
                raise ValueError("nonfinite proposal")
            rms, peak = float(self.rms[b][col]), float(self.peak[b][col])
            e.update(activation_rms=rms, activation_peak=peak, exposure=d*rms,
                     exposure_peak=d*peak, exposure_n=self.n)
        step = lambda e: abs(float(e["patch"]["delta"]))
        ceiling = min(map(step,out))*(1.+slack)
        near = [e for e in out if step(e)<=ceiling]
        near.sort(key=lambda e:(e["exposure"],e["exposure_peak"],step(e)))
        return near + [e for e in out if step(e)>ceiling]
