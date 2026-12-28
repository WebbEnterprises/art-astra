"""Pure Python replay of logged candidate coordinates, without touching committed edits.

Flatten the proposed patches for ONE unchanged parent, e.g.
    pool = [e for proposal in log for e in proposal['patch']]
    result = review(pool, check, parent_id, max_k=3)

check(patch) must preview on an isolated copy or inside a restoring trial context.
It returns {'target_ok': bool, 'old_out': [protected row IDs still out]}.
Use either exact decoding or semantic acceptance consistently in that callback.
Never consult a watch list inside check. Audit it separately after selection.
parent_id() returns an immutable fingerprint of the unchanged parent. A stale
fingerprint aborts replay. The caller retains every committed edit and manages
any subsequent retouching. This function never modifies the model.

Only the logged values at candidate coordinates are considered. The minimum
is local to this pool and the caller's checks. Exhaustive cost is combinatorial.
"""
from copy import deepcopy
from itertools import combinations
from math import hypot, isfinite


def review(pool, check, parent_id, *, max_k=None, max_checks=None):
    if (max_k is not None and max_k < 0) or (max_checks is not None and max_checks < 0):
        raise ValueError("budgets must be nonnegative")
    parent = parent_id()
    entries, seen, bases = [], set(), {}
    for original in pool:
        e = deepcopy(original)
        key = (e["b"], e["index"])
        d = float(e["delta"])
        if not isfinite(d):
            raise ValueError("nonfinite change")
        if "before" in e and bases.setdefault(key, e["before"]) != e["before"]:
            raise ValueError("conflicting parent values")
        if d and (key,d) not in seen:
            entries.append(e)
            seen.add((key,d))
    coords = [(e["b"], e["index"]) for e in entries]
    n = len(set(coords))
    end = min(n, max_k) if max_k is not None else n
    log = dict(status="open", patch=None, parent=parent, pool=entries,
               trials=[], reviews=[], complete_through=-1)
    for k in range(end+1):
        winner = None
        for ix in combinations(range(len(entries)), k):
            if len({coords[i] for i in ix}) != k:
                continue  # two different candidate values cannot occupy a single weight
            if max_checks is not None and len(log["trials"]) >= max_checks:
                return dict(log, reason="check budget")
            if parent_id() != parent:
                raise RuntimeError("parent changed before preview")
            patch = [entries[i] for i in ix]
            try:
                outcome = check(deepcopy(patch))
            finally:
                if parent_id() != parent:
                    raise RuntimeError("preview failed to restore the parent")
            ok, out = outcome["target_ok"], outcome["old_out"]
            if not isinstance(ok,bool) or not isinstance(out,(list,tuple)):
                raise ValueError("require target_ok bool and explicit old_out list")
            magnitudes = [abs(float(e["delta"])) for e in patch]
            peak, l2 = max(magnitudes,default=0.), hypot(*magnitudes)
            tid = len(log["trials"])
            log["trials"].append(dict(k=k, ids=list(ix), peak=peak, l2=l2,
                                      target_ok=ok, old_out=list(out)))
            if out:
                log["reviews"].append(dict(trial=tid, moved=list(out),
                    action="recheck moved rows jointly with the target on this parent"))
            elif ok:
                score = (peak,l2,ix)
                if winner is None or score < winner[0]:
                    winner = (score,tid,patch)
        log["complete_through"] = k
        if winner is not None:
            return dict(log,status="settled",k=k,trial=winner[1],patch=deepcopy(winner[2]))
    return dict(log,reason="cardinality budget" if end<n else "pool exhausted")
