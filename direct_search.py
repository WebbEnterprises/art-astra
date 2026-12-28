"""Look for a single, shared BF16 change from one unedited parameter state."""
import run, bench, pilot, joint, sys, time, itertools, json
import torch
import numpy as np
from arms import precision as P, split as S
from floors.sparse import bf, limits
from art_server.duet_trainer_v11 import method as M


def trace_paths(L, items, doc):
    """One graph per distinct tokenization per question. All at stock."""
    routes, groups, facts = [], [], []
    for owner, it in enumerate(items):
        target = it['term'].strip()
        target = target[:1].upper() + target[1:]
        group, seen = [], set()
        for text in (target, ' ' + target):
            ids = L.tok.encode(text, add_special_tokens=False)
            if tuple(ids) in seen:
                continue
            seen.add(tuple(ids))
            row = M.row_of(L, it, ids)
            graph, active, raw = P.trace(L, [row])
            del graph
            j = len(facts)
            facts.extend(active)
            group.append(len(routes))
            routes.append(dict(prompt=owner, text=text, ids=ids, traces=raw,
                               active=list(range(j, len(facts)))))
        groups.append(group)
    doc.update(paths=routes, active=[dict(pos=f[1], rival_order=f[2], lead=f[3]) for f in facts])
    return groups, [r['active'] for r in routes], facts


def reachable(facts, routes, b, aim, cap):
    """Necessary, not sufficient. Keep any site reaching a path's biggest shortfall.
    The union also retains single-prompt fallback candidates. No top-k cutoff."""
    ids = []
    for route in routes:
        if not route:
            continue
        *_, m, g, x = min((facts[i] for i in route), key=lambda f:f[3])
        if m >= aim:
            continue
        slopes = (g[b].T @ x[b]).abs_().flatten()
        ids.append(torch.where(slopes * cap >= aim - m - 1.e-6)[0])
    return torch.cat(ids).unique() if ids else torch.empty(0, dtype=torch.long)


def intervals(A, m, rows, w, lo, hi, aim):
    """For each site, intersect affine constraints, then snap *inwards* to BF16."""
    left, right = lo.copy(), hi.copy()
    valid = np.ones(len(w), dtype=bool)
    for k in rows:
        a, need = A[k], aim - m[k]
        z = np.divide(need, a, where=a!=0, out=np.zeros_like(a))
        left = np.where(a>0, np.maximum(left,z), left)
        right = np.where(a<0, np.minimum(right,z), right)
        if need > 0:
            valid &= a != 0
    valid &= left<=right
    left = bf(w + np.clip(left,lo,hi),np.ceil) - w
    right = bf(w + np.clip(right,lo,hi),np.floor) - w
    valid &= (left<=right) & (left>=lo) & (right<=hi)
    near = np.clip(np.zeros_like(w), left, right)
    far = np.where(abs(left)>abs(right),left,right)
    return valid & (near!=0), near, far


def propose(L, items, doc, aim=.045, cap=.08):
    """Rank all joint passes, retaining endpoints and nearer predicted steps."""
    if not items or not (0 < aim <= .3 and 0 < cap <= .08):
        raise ValueError('need questions, positive margin, legal cap')
    groups, routes, facts = trace_paths(L, items, doc)
    m = np.array([f[3] for f in facts])
    doc.update(aim=aim, cap=cap, blocks=[], total_sites=0)
    proposals = {}
    for b in range(L.nb):
        flat = L.dp(b).weight.detach().flatten()
        doc['total_sites'] += flat.numel()
        ids = reachable(facts, routes, b, aim, cap)
        stat = dict(block=b, through_reach=len(ids), joint_sites=0)
        doc['blocks'].append(stat)
        if not len(ids):
            continue
        r, c = ids // L.d_in, ids % L.d_in
        A = torch.stack([(g[b][:,r]*x[b][:,c]).sum(0) for *_,g,x in facts]).double().numpy()
        w = flat[ids].double().numpy()
        lo, hi = limits(w, cap)
        sites = set()
        for choice in itertools.product(*groups):
            rows = [k for path in choice for k in routes[path]]
            ok, near, far = intervals(A, m, rows, w, lo, hi, aim)
            for d in (near, far):
                for j in np.flatnonzero(ok):
                    vals = m + A[:,j]*d[j]
                    margins = [min((float(vals[k]) for k in path), default=.4) for path in routes]
                    leads = [max(margins[i] for i in group) for group in groups]
                    if min(leads) < aim - 1.e-7:
                        continue
                    p = S.make_entry(L,b,int(ids[j]),w[j],d[j])
                    sites.add(p['index'])
                    proposals[(b,p['index'],p['value'])] = dict(
                        patch=p, worst=min(leads), predicted=leads, by_path=margins)
        stat['joint_sites'] = len(sites)
    doc['candidates'] = sorted(proposals.values(), key=lambda x:
        (-x['worst'], abs(x['patch']['delta']), x['patch']['b'], x['patch']['index']))
    doc['joint_sites'] = sum(e['joint_sites'] for e in doc['blocks'])
    return doc['candidates']


@torch.no_grad()
def scores(L,row,b,ix,D):
    """Multiple proposals in ONE block. Only that suffix needs repeated evaluation."""
    cache=M.Bank(L,P.plain(L).fast,[row],[b],exact=True)
    loc=cache.pos[0]; ans=[]
    for part in D.split(12):
        h0=cache.h[0][b].expand(len(part),-1,-1).contiguous()
        def tap(m,inputs,out):
            return out.index_add(2,ix//L.d_in,inputs[0][:,:,ix%L.d_in]*part[:,None,:])
        with M.hooked([(L.dp(b),tap)]):
            for c in range(b,L.nb):
                h0=L.layers[c](h0,**cache.kw[0][c])
                if isinstance(h0,tuple):h0=h0[0]
        H=L.dec.norm(h0[:,loc['p']])
        for h in H.split(max(1,48//len(loc['y']))):
            v=L.logits_of(h); T=loc['y']; idx=torch.arange(len(T)); good=v[:,idx,T].clone()
            v[:,idx,T]=-torch.inf
            ans.extend((good-v.amax(2)).amin(1).tolist())
    return ans


def score_proposals(L, items, doc):
    """Independent counterfactuals. No weight writes, no stacking.
    Add delta times the observed input column to the selected output row,
    then run the real suffix and compare to the strongest rival at every token."""
    trials = doc['candidates']
    for e in trials:
        e['virtual'] = [None] * len(doc['paths'])
    for b in sorted({e['patch']['b'] for e in trials}):
        group = [e for e in trials if e['patch']['b'] == b]
        for start in range(0,len(group),256):
            batch = group[start:start+256]
            ix, inv = torch.tensor([e['patch']['index'] for e in batch]).unique(return_inverse=True)
            D = torch.zeros(len(batch),len(ix))
            D[torch.arange(len(batch)),inv] = torch.tensor([e['patch']['delta'] for e in batch])
            assert (D.count_nonzero(1)==1).all()
            for j, route in enumerate(doc['paths']):
                row = M.row_of(L,items[route['prompt']],route['ids'])
                values = scores(L,row,b,ix,D)
                for e,v in zip(batch,values,strict=True):
                    e['virtual'][j] = v
        print('suffix',b,len(group),flush=True)
    for e in trials:
        e['greedy_path_leads'] = [max(e['virtual'][j] for j,p in enumerate(doc['paths'])
                                       if p['prompt']==i) for i in range(len(items))]
        e['verified_floor'] = min(e['greedy_path_leads'])


def priority(e):
    return abs(e['patch']['delta']), -e['verified_floor'], e['patch']['b'], e['patch']['index']


def read(L,items):
    from art_server.engine.learner import grade
    res=[]
    for it in items:
        reply=L.reply(it['q'])
        g=grade(reply,it['forms'],it['rivals'])
        res.append(dict(answer=reply['text'], tokens=[int(x) for x in reply['tokens']],
                        exact=bool(g['exact'] and g['hit'] and
                                   reply['text'].strip().casefold()==it['term'].strip().casefold())))
    return res


def check(L,items,e,old):
    p=e['patch']
    def val():
        return L.dp(p['b']).weight.detach().flatten()[p['index']].item()
    assert val()==p['before']
    with S.preview(L,[p]):
        assert val()==p['value']
        answers=read(L,items)
        ok=all(a['exact'] for a in answers)
        out=bench.still(L,old) if ok else None
    assert val()==p['before']
    return dict(patch=p, answers=answers, protected_out=out, passed=ok and not out)


def choose(L,items,old,doc):
    """Choose the smallest tested movement clearing the virtual reserve and the real grading gate."""
    eligible = sorted([e for e in doc['candidates'] if e['verified_floor']>=doc['aim']],key=priority)
    doc['eligible']=len(eligible)
    doc['trials']=[]
    for e in eligible:
        test=check(L,items,e,old)
        doc['trials'].append(test)
        if test['passed']:
            doc['winner']=test['patch']
            return
    doc.update(winner=None,review='Revisit paths, lower reserve, and remeasure near misses before adding sites.')


def main(model,out):
    import hashlib
    from pathlib import Path
    with (Path(model)/'model.safetensors-00001-of-00001.safetensors').open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    L=bench.load(model)
    pilot.spill(L)
    data=joint.data(L)
    items=[data[22],data[20]]
    old,watch=pilot.prep(L)
    doc=dict(questions=[it['q'] for it in items],model_sha256=sha,
             stock=read(L,items),protected=len(old),monitor=len(watch))
    t=time.perf_counter()
    candidates=propose(L,items,doc)
    doc['time_search']=time.perf_counter()-t
    bench.save(out,doc)
    print(len(candidates),doc['joint_sites'],doc['time_search'],flush=True)
    score_proposals(L,items,doc)
    doc['time_with_suffix']=time.perf_counter()-t
    bench.save(out,doc)
    choose(L,items,old,doc)
    doc['time_with_selection']=time.perf_counter()-t
    print('selected',doc['winner'],len(doc['trials']),doc['time_with_selection'],flush=True)
    bench.save(out,doc)
    if doc['winner']:
        with S.preview(L,[doc['winner']]):
            doc['monitor_out']=bench.still(L,watch)
    doc['restored']=read(L,items)
    assert doc['restored']==doc['stock']
    bench.save(out,doc)


if __name__=='__main__':
    main(*sys.argv[1:])
