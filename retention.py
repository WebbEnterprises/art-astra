"""Advisory, parent-scoped CPU replay for the public bench.ask retention rule."""
from copy import deepcopy
from hashlib import sha256
import math
from time import perf_counter

import bench
import torch
from arms import precision as P
from art_server.dot_art_trainer_v2 import method as M
from art_server.engine.learner import grade


def _stamp(L, b):
    # Torch version counters alone miss edits made via parameter.data.
    w = L.dp(b).weight.detach().contiguous()
    return (tuple(w.shape), w.dtype, sha256(memoryview(w.view(torch.uint8).numpy())).digest())


def _bytes(bank):
    storage = {}
    def visit(x):
        if torch.is_tensor(x):
            s = x.untyped_storage()
            storage[s.data_ptr()] = s.nbytes()
        elif isinstance(x, (tuple, list, dict)):
            for v in (x.values() if isinstance(x, dict) else x):
                visit(v)
    visit((bank.h, bank.kw, bank.pos))
    return sum(storage.values())


class Replay:
    """One fixed parent, many serialized down-only previews. Never writes weights."""

    def __init__(self, L, held, *, stride=4, margin=.02, max_mb=128):
        if (type(stride) is not int or stride < 1 or not math.isfinite(margin)
                or margin < 0 or not math.isfinite(max_mb) or max_mb < 0):
            raise ValueError('invalid replay configuration')
        self._L, self._held = L, deepcopy(list(held))
        self.margin = margin
        self.invalidate()
        self._index = []
        budget = int(max_mb * 2**20)
        if not budget or not self._held:
            return
        rows = []
        for i, item in enumerate(self._held):
            tokens = item.get('tokens')
            if (not item.get('right') or item.get('long') or not tokens or len(tokens) >= 64
                    or any(t in L.stops for t in tokens)):
                continue
            text = L.tok.decode(tokens)
            if text != item.get('text') or not grade(dict(text=text, stop=True),
                                                     item['forms'], item['rivals'])['hit']:
                continue
            self._index.append(i)
            rows.append(M.row_of(L, item, tokens))
        if not rows:
            return
        keep = list(range(0, L.nb, stride))
        # Avoid allocating a bank whose hidden states alone exceed the budget.
        lengths = sorted(len(r['ids']) + len(r['tg']) - 1 for r in rows)
        padded = sum(len(batch)*batch[-1] for batch in
                     (lengths[i:i+32] for i in range(0, len(lengths), 32)))
        if padded * L.d_out * 4 * len(keep) > budget:
            return
        with torch.no_grad(), torch.autocast('cpu', enabled=False):
            bank = M.Bank(L, P.plain(L).fast, rows, keep, exact=True)
        size = _bytes(bank)
        if size > budget:
            return
        self._prefix = [_stamp(L, i) for i in range(keep[-1])]
        self._settings = self._signature()
        self.cache_bytes, self.keep, self._bank = size, tuple(keep), bank

    def _signature(self):
        L = self._L
        return (id(L.tok), id(L.dec), L.nb, L.stop_tok, frozenset(L.stops),
                getattr(L, 'suffix', None), getattr(L, 'system', None),
                tuple(id(L.layers[i]) for i in range(L.nb)))

    def invalidate(self):
        """Release all checkpoints. Further checks use individual native decoding."""
        self._bank, self.keep, self.cache_bytes, self._prefix = None, (), 0, []

    @torch.no_grad()
    def check(self, first_block):
        """Supply the minimum touched block across this preview, or None if unknown."""
        t = perf_counter()
        L, held = self._L, self._held
        if first_block is not None and (type(first_block) is not int or not 0 <= first_block < L.nb):
            raise ValueError('first_block must be a zero-based block index or None')
        fast = set()
        if self._bank is not None and self._settings != self._signature():
            self.invalidate()
        with torch.autocast('cpu', enabled=False):
            if self._bank is not None and first_block is not None:
                # A checkpoint at c is the input TO c. Only [0, c) is skipped.
                c = max(b for b in self.keep if b <= first_block)
                for b in range(c):
                    if _stamp(L, b) != self._prefix[b]:
                        c = max(k for k in self.keep if k <= b)
                        break
                leads = self._bank.leads(c, store=False, exact=True)
                for i, v in zip(self._index, leads, strict=True):
                    if math.isfinite(v) and v > self.margin:
                        fast.add(i)
            ix = [i for i in range(len(held)) if i not in fast]
            fresh = bench.ask(L, [held[i] for i in ix], alone=True) if ix else []
        out = [i for i, item in zip(ix, fresh, strict=True) if not item['right']]
        return dict(out=out, held=len(held), fast=len(fast), decoded=len(ix),
                    seconds=perf_counter()-t)
