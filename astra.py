"""ART Astra 2.0. Experimental CPU sparse trainer. Direct all-block search plus
bounded adaptive multiple touches. Each completed edit lives only in RAM.
A compatible host must still recheck, repair, audit, and certify independently.
"""
import run, bench, torch, time, itertools, math, contextlib
import numpy as np
from collections import Counter
from arms import split as S, precision as P, dot_resolver as R
from floors.sparse import limits
from art_server.dot_art_trainer_v2 import method as M

ENGINE='art_astra_v2'
VERSION='2.0-preview'


def allowed(p,branch,per_block,skip):
    return (p['b'] not in skip and
            (not per_block or sum(t['b']==p['b'] for t in branch)<per_block) and
            all((t['b'],t['index'])!=(p['b'],p['index']) for t in branch))


def shortlist(options,branch,per_block,skip):
    """Keep the best of each location strategy in play. Never allocate extra weights by default."""
    legal=[e for e in options if allowed(e['patch'],branch,per_block,skip)]
    def key(e):
        p=e['patch']
        return abs(p['delta']),-e['worst'],p['b'],p['index']
    legal.sort(key=key)
    if branch and legal:
        used={t['b'] for t in branch}
        other=next((i for i,e in enumerate(legal)
            if (e['patch']['b'] in used)!=(legal[0]['patch']['b'] in used)),None)
        if other is not None:
            legal.insert(1,legal.pop(other))
    return legal


def actual(L,items):
    """Fully nonlinear target-path check including each stop and all competing IDs."""
    rows=[];groups=[]
    for it in items:
        start=len(rows)
        s=it['term'].strip()
        s=s[:1].upper()+s[1:]
        for v in (s,' '+s):
            ids=L.tok.encode(v,add_special_tokens=False)
            rows.append(M.row_of(L,it,ids))
        groups.append((start,start+2))
    leads=M.Bank(L,P.plain(L).fast,rows,[0],exact=True).first
    return [max(leads[i:j]) for i,j in groups]


def partial(L,items,branch,per_block,skip,cap,aim,left,cached=None):
    """Estimate which single push best improves the bottleneck. The looser reach
    cutoff uses the budget still available. All proposals still obey the one-step cap.
    Evaluate the nearest two legal endpoints by sign (both full signed pushes)."""
    doc={'resolver':{}}
    groups,routes,F=cached if cached else R._trace(L,items,doc)
    m=np.array([f[3] for f in F])
    def objective(a):
        weak=[a[k].min(axis=0) if k else np.full(a.shape[1],.4) for k in routes]
        return np.stack([np.maximum.reduce([weak[i] for i in group]) for group in groups]).min(axis=0)
    start=float(objective(m[:,None])[0])
    options=[]
    for b in range(L.nb):
        if b in skip or (per_block and sum(t['b']==b for t in branch)>=per_block):continue
        ids=R._reachable(F,routes,b,aim,cap*left)
        for t in branch:
            if t['b']==b:ids=ids[ids!=t['index']]
        for ix in ids.split(4096):
            if not len(ix):continue
            r,c=ix//L.d_in,ix%L.d_in
            A=torch.stack([(g[b][:,r].double()*x[b][:,c].double()).sum(0) for *_,g,x in F]).numpy()
            w=L.dp(b).weight.detach().flatten()[ix].double().numpy()
            for d in limits(w,cap):
                v=objective(m[:,None]+A*d)
                j=int(v.argmax())
                if v[j]>start+1.e-6 and d[j]!=0:
                    options.append(dict(patch=S.make_entry(L,b,int(ix[j]),w[j],d[j]),worst=float(v[j])))
    return start,sorted(options,key=lambda e:(-e['worst'],abs(e['patch']['delta'])))


def search(D,items,event,cap=.08,aim=.045,max_sites=5,per_block=None,skip=(),probes=3,rapid=False,*,proposer=None):
    """Bounded adaptive proposals. No writes survive this function. Inspect event on failure."""
    if not (1<=max_sites<=8 and 0<cap<=.08 and 0<aim<=.3 and 1<=probes<=12):
        raise ValueError('invalid sparse search limits')
    if per_block is not None and not (1<=per_block<=max_sites):
        raise ValueError('invalid per-block limit')
    L=D.L
    event.update(steps=[],review=[],tests=[],cap=cap,aim=aim,max_sites=max_sites,per_block=per_block)
    notify=getattr(D,'notify',lambda *a,**kw:None)
    gated=[]
    def check(patch,why,measured=None):
        D.tick()
        r=dict(patch=patch,kind=why)
        event['tests'].append(r)
        notify('probe',patch=patch,kind=why)
        with S.preview(L,patch):
            if measured is not None:
                event['reuse']=event.get('reuse',0)+1
            r['leads']=measured if measured is not None else actual(L,items)
            if not r['leads'] or not all(math.isfinite(v) and v>1.e-4 for v in r['leads']):
                r['reason']='a target path lost'
                return False
            # Use the same Desk retention machinery as Dot. Full post-edit audit is separate.
            D.checked=D.just=None
            try:
                out,_=D.broken(min(e['b'] for e in patch))
            finally:
                D.checked=D.just=None
            r['out']=list(out)
            if out:
                r['reason']='protected answer moved'
                notify('risk',ids=out)
                for i in out:
                    if i not in gated:gated.append(i)
                event['review'].append(dict(guard_ids=list(out),patch=patch))
                return False
            r['pass']=True
            return True
    branch=[]
    if rapid:
        from arms.quick import one_sweep
        quick=event['quick']={}
        bids=shortlist(one_sweep(L,items,quick,aim,cap),[],per_block,skip)
        if bids and check([bids[0]['patch']],'fast first token'):
            return [bids[0]['patch']]
        event['review'].append(dict(reason='fast path unavailable or failed, full trace next'))
    for step in range(max_sites):
        record=dict(step=step+1,tests=[])
        event['steps'].append(record)
        D.tick('ART Astra • scanning all blocks')
        local={}
        fit=items+[D.rows[i] for i in gated[:2] if not D.rows[i].get('long')]
        with S.preview(L,branch):
            memo=[]
            extra={'trace_cache':memo} if getattr(D,'reuse',False) else {}
            propose=R.propose if proposer is None else proposer
            opts=shortlist(propose(L,fit,local,aim,cap,**extra),branch,per_block,skip)
        if step==0 and local.get('paths') and all(
                any(path['prompt']==i and min(t['lead'] for t in path['traces'])>1.e-4
                    for path in local['paths']) for i in range(len(items))):
            event['status']='already correct on target path'
            return []
        # Any deferred observation must see the original parent, with
        # every temporary scalar restored, even on a later step.
        if opts and hasattr(D,'exposure'):
            record['size_first']=opts[0]['patch']
            opts=D.exposure.rank(opts)
            if branch:
                used={t['b'] for t in branch}
                j=next((i for i,v in enumerate(opts) if (v['patch']['b'] in used)!=(opts[0]['patch']['b'] in used)),None)
                if j is not None:opts.insert(1,opts.pop(j))
            record['ranking']=opts[:probes]
        record.update(trace=local['resolver'],through_reach=sum(z['through_reach'] for z in local['blocks']),
                      blocks=local['blocks'],sites=local['joint_sites'],options=len(opts),
                      finalists=[x['patch'] for x in opts[:probes]])
        record['paths']=local.get('paths',[])
        notify('map',step=step+1,blocks=record['blocks'],options=len(opts),sites=record['sites'],
               top=opts[0] if opts else None,reach=record['through_reach'],trace=record['trace'])
        found=None
        for idx,e in enumerate(opts[:probes]):
            p=branch+[e['patch']]
            if check(p,'finish'):
                found=p
                break
        if found is not None:
            # Complete cardinality review of the recorded values, including non-nested subsets.
            for k in range(1,len(found)):
                ranked=sorted(itertools.combinations(found,k),key=lambda a:
                              (max(abs(p['delta']) for p in a),sum(p['delta']**2 for p in a)))
                for part in ranked:
                    if check(list(part),'subset'):
                        return list(part)
            return found
        # A shortlist miss starts a review. Each subsequent move is a separate scalar.
        if len(branch)+1>=max_sites:break
        event['review'].append(dict(step=step+1,reason='no verified finish',carry=branch.copy()))
        with S.preview(L,branch):
            args=(memo[0],) if memo else ()
            record['trace_reused']=bool(memo)
            prior,slate=partial(L,fit,branch,per_block,skip,cap,aim,max_sites-len(branch),*args)
            memo.clear()
        record['partials']=slate[:probes]
        moved=False
        for e in slate[:probes]:
            with S.preview(L,branch+[e['patch']]):
                leads=actual(L,fit)
            record['tests'].append(dict(patch=e['patch'],before=prior,leads=leads))
            if all(map(math.isfinite,leads)) and min(leads)>prior+1.e-4:
                branch.append(e['patch'])
                notify('advance',patch=branch,leads=leads)
                record['touch']=e['patch']
                moved=True
                if min(leads)>1.e-4 and check(branch.copy(),'partial win',leads if len(fit)==len(items) else None):
                    for k in range(1,len(branch)):
                        for part in itertools.combinations(branch,k):
                            if check(list(part),'subset'):return list(part)
                    return branch
                break
        if not moved:break
    event['review'].append(dict(reason='no clean solution in branch',branch=branch))
    return None


def tiny_edit(D,rows,choose=(),hold=(),*,skip=(),old=False,cap=.08,aim=.045,
              max_sites=5,per_block=None,probes=3,rapid=False):
    """Dot-style repair entry. Use on a worker-private Desk for short exact-name lessons.
    No broad fallback is invoked automatically. Keep deferred work explicit."""
    if getattr(D,'astra_invalid',False):
        raise RuntimeError('Discard the invalidated private desk before continuing.')
    begin=time.perf_counter()
    if not hasattr(D,'astra_events'):D.astra_events=[]
    event=dict(engine=ENGINE,status='review')
    D.astra_events.append(event)
    items=list(rows)
    # Reject alternate lesson semantics, pending losses and unattended host-only modes.
    invalid=(not items or len(items)>4 or old or hold or choose or D.out or
             any(r.get('long') or not r.get('term') or
                 D.L.tok.decode(r['tg'],skip_special_tokens=True).strip().casefold()!=r['term'].strip().casefold()
                 for r in items))
    if invalid:
        event['review']=[dict(reason='requires native host repair or lesson review')]
        patch=None
    else:
        patch=search(D,items,event,cap,aim,max_sites,per_block,skip,probes,rapid)
    if patch:
        b=min(e['b'] for e in patch)
        # Settle from the earliest affected block to invalidate every later cache.
        D.tick()
        D.last=(b,D.L.dp(b).weight.detach().clone()) if len(patch)==1 else None
        D.checked=D.just=D.spare=None
        try:
            S.install(D.L,patch)
            D.settle_in(b)
        except BaseException:
            for p in patch:
                D.L.dp(p['b']).weight.data.flatten()[p['index']]=p['before']
            D.astra_invalid=True
            raise
        event.update(status='in RAM, pending independent audit',patch=patch)
    elapsed=time.perf_counter()-begin
    event['seconds']=elapsed
    count=len(items) if patch is not None else 0
    report=dict(block=b if patch else None,nudge=count,right=count,of=len(items),
                moved=0,weights=len(patch or []))
    return dict(ok=patch is not None,engine=ENGINE,block=report['block'],blocks=[p['b'] for p in patch or []],
                weights=report['weights'],right=count,trial=[report],history=[dict(block=p['b']) for p in patch or []],
                broke=[],held=0,seconds=elapsed,new_wordings=0,new_wordings_of=0,patch=patch or [])
