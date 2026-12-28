"""Fast proposal pass for direct_search, using independent CPU decoder rows.

One forward pass covers the space/no-space spellings and all their tokens.
Each backward pass gets one margin gradient per still-active batch row. We
reuse the public Duet scorer, including its treatment of stop tokens. Paths
are kept distinct even where the first answer is scored at the same prefix.
The solver assumes a causal decoder in evaluation mode, with no information
exchanged across examples. Batch shape may alter floating-point rounding.

This returns proposals only. As in direct_search, only two tokenizations,
selected rivals, a tangent model and interval endpoints are considered.
Validate by decoding each proposed change alone and replaying retained
answers. Call direct_search.propose for independent single-route traces.
"""
from types import SimpleNamespace
from itertools import product
import time
import direct_search as D
import numpy as np
import torch
from arms import split as S
from art_server.duet_trainer_v11 import method as M
from floors.sparse import limits


def _sweeps(margins, active, perturb):
    """Independent rows imply d(sum_i margin_i)/dz_j = d(margin_j)/dz_j."""
    for depth in range(max(map(len, active), default=0)):
        batch = [(k, tasks[depth]) for k, tasks in enumerate(active) if len(tasks) > depth]
        values = torch.stack([margins[i, r] for _, (i, r) in batch])
        grads = torch.autograd.grad(values.sum(), perturb,
                                   retain_graph=any(len(a) > depth + 1 for a in active))
        for owner, task in batch:
            yield owner, task, [g[owner].detach() for g in grads]


def _trace_batch(L, rows, *, weakest_only=False):
    # Use only the Bank position and lead helpers. Bank.__init__ would run
    # the decoder once before replaying it with the gradient hooks installed.
    bank = SimpleNamespace(L=L, rows=rows)
    pos = M.Bank._spots(bank, list(range(len(rows))))
    bank.pos = [pos]
    seqs = [list(r['ids']) + list(r['tg'][:-1]) for r in rows]
    width = max(map(len, seqs))
    padded = torch.tensor([s + [s[-1]] * (width - len(s)) for s in seqs])
    X, Z = {}, {}

    def tap(b):
        def save(module, args, out):
            if b in Z or out.ndim != 3 or out.shape[:2] != padded.shape:
                raise ValueError('unsupported down projection layout')
            X[b] = args[0].detach()
            Z[b] = torch.zeros_like(out, requires_grad=True)
            return out + Z[b]
        return save

    raw, facts, tasks = [[[] for _ in rows] for _ in range(3)]
    with torch.enable_grad(), M.hooked([(L.dp(b), tap(b)) for b in range(L.nb)]):
        hidden = L.hidden(padded)
        m, rival = M.Bank.lead(bank, hidden, 0, 2)
        if not torch.isfinite(m).all():
            raise ValueError('nonfinite batched margin')
        for i in range(len(m)):
            k, t = int(pos['k'][i]), int(pos['t'][i])
            for r, threshold in enumerate((.8, .4)):
                lead = float(m[i, r].detach())
                raw[k].append(dict(owner=k, pos=t, lead=lead, rival=int(rival[i, r]),
                                   right=int(pos['y'][i])))
                if lead < threshold:
                    tasks[k].append((i, r))
        if weakest_only:
            # Coverage experiment only. One task per independent route, including
            # late tokens and stops. This relaxed screen must never authorize edits.
            tasks = [[min(a, key=lambda ij: float(m[ij].detach()))] if a else [] for a in tasks]
        for k, (i, r), grads in _sweeps(m, tasks, [Z[b] for b in range(L.nb)]):
            # Positions strictly after the predicting position cannot affect it.
            end = int(pos['p'][i]) + 1
            facts[k].append((k, int(pos['t'][i]), r, float(m[i, r].detach()),
                             [g[:end] for g in grads],
                             [X[b][k, :end] for b in range(L.nb)]))
    return raw, facts, max(map(len, tasks))


def _trace(L, items, doc, *, path_batch=4, weakest_only=False):
    if type(path_batch) is not int or not 1 <= path_batch <= 10:
        raise ValueError('expected between 1 and 10 path rows')
    paths, rows, groups = [], [], []
    for owner, it in enumerate(items):
        group, seen = [], set()
        text = it['term'].strip()
        text = text[:1].upper() + text[1:]
        for spelling in (text, ' ' + text):
            ids = L.tok.encode(spelling, add_special_tokens=False)
            if tuple(ids) in seen:
                continue
            seen.add(tuple(ids))
            rows.append(M.row_of(L, it, ids))
            group.append(len(paths))
            paths.append(dict(prompt=owner, text=spelling, ids=ids))
        groups.append(group)
    facts, sweeps = [], 0
    # Bound the transient graph size. Row IDs in the log remain global.
    for start in range(0, len(rows), path_batch):
        kwargs = {'weakest_only': True} if weakest_only else {}
        raw, parts, n = _trace_batch(L, rows[start:start+path_batch], **kwargs)
        sweeps += n
        for k, (traces, part) in enumerate(zip(raw, parts, strict=True), start):
            if len(traces) != len(rows[k]['tg']) * 2:
                raise ValueError('incomplete batched trace')
            j = len(facts)
            facts.extend((k, *f[1:]) for f in part)
            paths[k].update(traces=[dict(t, owner=k) for t in traces],
                            active=list(range(j, len(facts))))
    doc.update(paths=paths, active=[dict(pos=f[1], rival_order=f[2], lead=f[3]) for f in facts])
    doc['resolver'].update(backward_passes=sweeps, forward_passes=(len(rows)+path_batch-1)//path_batch)
    return groups, [p['active'] for p in paths], facts


def _reachable(facts, routes, b, aim, cap):
    """Bound each slope by ||g[:,r]||₂ ||x[:,c]||₂, then test actual dots.

    Only remove entire rows/columns unable to meet a route's largest
    shortfall even with the largest opposite norm. Work in double before
    forming the dots. The tolerance is numerical slack, not a formal proof.
    """
    hits = []
    for path in routes:
        if not path:
            continue
        *_, lead, gs, xs = min((facts[i] for i in path), key=lambda f: f[3])
        if lead >= aim:
            continue
        g, x = gs[b].double(), xs[b].double()
        gn = torch.linalg.vector_norm(g, dim=0)
        xn = torch.linalg.vector_norm(x, dim=0)
        need = aim - lead - 1.e-6
        rr = torch.where(gn * (cap * xn.max()) >= need)[0]
        cc = torch.where(xn * (cap * gn.max()) >= need)[0]
        if not rr.numel() or not cc.numel():
            continue
        a = g.index_select(1, rr).T @ x.index_select(1, cc)
        u, v = torch.where(a.abs_().mul_(cap) >= need)
        hits.append(rr[u] * x.shape[1] + cc[v])
    return torch.cat(hits).unique() if hits else torch.empty(0, dtype=torch.long)


def propose(L, items, doc, aim=.045, cap=.08, trace_cache=None):
    """Drop-in for direct_search.propose. No weight changes or adjudication."""
    if not items or not (0 < aim <= .3 and 0 < cap <= .08):
        raise ValueError('need questions, positive margin, legal cap')
    doc['resolver'] = dict(mode='batched', projection='Cauchy screen, float64 dots')
    start = time.perf_counter()
    try:
        groups, routes, facts = _trace(L, items, doc)
    except (AttributeError, RuntimeError, NotImplementedError, ValueError, TypeError, AssertionError) as exc:
        doc['resolver'] = dict(mode='reference', reason=f'{type(exc).__name__}: {exc}')
    if doc['resolver']['mode'] == 'reference':
        return D.propose(L, items, doc, aim, cap)
    doc['resolver']['trace_seconds'] = time.perf_counter() - start
    if trace_cache is not None:
        trace_cache.append((groups, routes, facts))
    m = np.array([f[3] for f in facts])
    doc.update(aim=aim, cap=cap, blocks=[], total_sites=0)
    proposals = {}
    for b in range(L.nb):
        flat = L.dp(b).weight.detach().flatten()
        doc['total_sites'] += flat.numel()
        ids = _reachable(facts, routes, b, aim, cap)
        stat = dict(block=b, through_reach=len(ids), joint_sites=0)
        doc['blocks'].append(stat)
        sites = set()
        for ix in ids.split(4096):
            if not len(ix):
                continue
            r, c = ix // L.d_in, ix % L.d_in
            A = torch.stack([(g[b].index_select(1, r).double() *
                              x[b].index_select(1, c).double()).sum(0)
                             for *_, g, x in facts]).numpy()
            w = flat[ix].double().numpy()
            lo, hi = limits(w, cap)
            for choice in product(*groups):
                rows = [k for path in choice for k in routes[path]]
                ok, near, far = D.intervals(A, m, rows, w, lo, hi, aim)
                for j in np.flatnonzero(ok):
                    for d in (near[j], far[j]):
                        key = b, int(ix[j]), float(w[j]+d)
                        if key in proposals:
                            continue
                        vals = m + A[:, j] * d
                        margins = [min((float(vals[k]) for k in path), default=.4)
                                   for path in routes]
                        leads = [max(margins[i] for i in group) for group in groups]
                        if min(leads) < aim - 1.e-7:
                            continue
                        p = S.make_entry(L, b, key[1], w[j], d)
                        sites.add(key[1])
                        proposals[key] = dict(patch=p, worst=min(leads),
                                              predicted=leads, by_path=margins)
        stat['joint_sites'] = len(sites)
    doc['candidates'] = sorted(proposals.values(), key=lambda e:
        (-e['worst'], abs(e['patch']['delta']), e['patch']['b'], e['patch']['index']))
    doc['joint_sites'] = sum(e['joint_sites'] for e in doc['blocks'])
    return doc['candidates']
