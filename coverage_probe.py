"""Experimental one-sweep proposal and measured coverage on public opening prompts.

Unlike the complete active-margin pass, keep only the weakest local margin on
each answer route. A gain counts only after fresh decoding and all protections.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import run, bench, pilot, reproduce
import numpy as np
import torch
from arms import split, dot_resolver as R
from floors.sparse import limits
from route_intervals import endpoints
from phrasing_probe import items, session, stamp


def gains(before, after):
    if len(before)!=len(after) or any(a['q']!=b['q'] for a,b in zip(before,after)):
        raise ValueError('Use the same ordered questions on both sides')
    if any(a['right'] and not b['right'] for a,b in zip(before,after)):
        return -1
    return sum(b['right'] and not a['right'] for a,b in zip(before,after))


def shortlist(L,fit,seen,doc,cap=.08,aim=.16):
    if not 1<=len(fit)<=5:
        raise ValueError('one to five questions required')
    t=perf_counter()
    trace={'resolver':{}}
    groups,routes,facts=R._trace(L,fit,trace,path_batch=10,weakest_only=True)
    doc.update(**trace['resolver'],seconds_trace=perf_counter()-t,
               margins=[dict(path=k,position=j,rival=r,margin=m) for k,j,r,m,*_ in facts])
    if doc['forward_passes']!=1 or doc['backward_passes']>1:
        raise ValueError('Expected at most one backward sweep per trace')
    right=np.array([r['right'] for r in fit],dtype=bool)
    m=np.array([f[3] for f in facts])
    # At least one miss must improve. Keep the union over those prompts.
    failed=[routes[i] for ok,g in zip(right,groups) if not ok for i in g]
    ranking=[]
    checked=0
    for b in range(L.nb):
        flat=L.dp(b).weight.detach().flatten()
        ids=R._reachable(facts,failed,b,aim,cap)
        checked+=len(ids)
        for ix in ids.split(2048):
            if not len(ix):
                continue
            r,c=ix//L.d_in,ix%L.d_in
            A=torch.stack([(g[b].index_select(1,r).double()*x[b].index_select(1,c).double()).sum(0)
                           for *_,g,x in facts]).numpy()
            w=flat[ix].double().numpy()
            lo,hi=limits(w,cap)
            # Generate possible moves at the edges where one prompt becomes
            # feasible. Re-score each edge on every prompt. No subset enumeration.
            offers=[endpoints(A,m,[g],routes,w,lo,hi,aim) for g in groups]
            jj,dd=[np.concatenate(v) for v in zip(*offers)]
            if not len(jj):
                continue
            z=m[:,None]+A[:,jj]*dd
            by_path=[z[path].min(0) if path else np.full(len(jj),.4) for path in routes]
            leads=np.stack([np.maximum.reduce([by_path[i] for i in g]) for g in groups])
            coverage=(leads[~right]>=aim-1e-7).sum(0)
            safe=(leads[right]>0).all(0)
            # Prefer small moves at equal coverage. The last tie favors less residual deficit.
            residual=np.maximum(aim-leads,0).sum(0)
            for i in np.lexsort((residual,np.abs(dd),-coverage)):
                if coverage[i]<1:
                    break
                j=jj[i]
                coord=(b,int(ix[j]))
                if not safe[i] or coord in seen:
                    continue
                ranking.append(dict(patch=split.make_entry(L,*coord,w[j],dd[i]),
                                    predicted=int(coverage[i]),residual=float(residual[i])))
                # Diversify candidate blocks, regardless of how dense the best block is.
                break
    doc.update(reachable=checked,seconds_propose=perf_counter()-t)
    return sorted(ranking,key=lambda x:(-x['predicted'],abs(x['patch']['delta']),x['residual']))


def replies(rows):
    return [dict(text=r['text'],right=r['right'],stop=r['stop'],tokens=r['tokens']) for r in rows]


def compare(L,case,protect):
    fit,held,probes,contrasts=items(case,protect)
    pristine=stamp(L)
    s=session(L)
    before=s.read(fit,'initial')
    guards=s.read(held,'protection')
    if not all(r['right'] for r in guards):
        raise ValueError('Protected reply missed at baseline')
    # This follow-up intentionally promotes initially correct contrasts to
    # protection. They are diagnostics in the earlier comparison only.
    nearby=s.read(contrasts,'baseline contrast')
    locked=[r for r in nearby if r['right']]
    report=dict(term=case['term'],initial=replies(before),contrast_initial=replies(nearby),
                protected_contrasts=[r['q'] for r in locked],steps=[],net=[])
    moves=report['net']
    seen=set()
    start=perf_counter()
    with ExitStack() as installed:
        for _ in range(2):
            if all(r['right'] for r in before):
                break
            step=dict(tests=[])
            report['steps'].append(step)
            candidates=shortlist(L,before,seen,step)
            for candidate in candidates[:3]:
                p=candidate['patch']
                with split.preview(L,[p]):
                    checked=s.read(fit,'fresh greedy generation on trial')
                    new=gains(before,checked)
                    trial=dict(**candidate,actual=new,replies=replies(checked))
                    step['tests'].append(trial)
                    if new<=0:
                        continue
                    fresh=s.read(held,'fresh protection check')
                    trial.update(protected=sum(x['right'] for x in fresh),
                                 unchanged=sum(a['tokens']==b['tokens'] and a['stop']==b['stop']
                                               for a,b in zip(guards,fresh)))
                    trial['guard_replies']=replies(fresh)
                    close=s.read(locked,'protected contrasts')
                    trial['contrast_replies']=replies(close)
                    if not all(r['right'] for r in fresh+close):
                        continue
                installed.enter_context(split.preview(L,[p]))
                seen.add((p['b'],p['index']))
                moves.append(p)
                before=checked
                trial['accepted']=True
                break
            else:
                break
        report['seconds']=perf_counter()-start
    # Compress a two-step chain only if a single stored move recovers all five.
    if len(moves)==2 and all(x['right'] for x in before):
        t=perf_counter()
        report['reduction']=[]
        for p in sorted(moves,key=lambda p:abs(p['delta'])):
            with split.preview(L,[p]):
                checked=s.read(fit+held+locked,'singleton reduction')
            ok=all(x['right'] for x in checked)
            report['reduction'].append(dict(patch=p,all_pass=ok))
            if ok:
                report['net']=[p]
                break
        report['seconds']+=perf_counter()-t
    with split.preview(L,report['net']):
        for k,rows in dict(fit=fit,protected=held,probe=probes,contrast=contrasts).items():
            report[k]=replies(s.read(rows,'frozen diagnostic'))
        report['score']={k:sum(r['right'] for r in report[k]) for k in ('fit','protected','probe','contrast')}
    if stamp(L)!=pristine:
        raise RuntimeError('Failed to restore model')
    report['restored']=True
    report['complete']=(report['score']['fit']==len(fit) and report['score']['protected']==len(held)
                        and gains(nearby,[dict(r,q=c['q']) for c,r in zip(contrasts,report['contrast'])])>=0)
    return report


def main(model,out):
    lock=reproduce.load('model-lock.json')
    reproduce.verify_dir(model,lock['sha256'])
    L=bench.load(model)
    pilot.spill(L)
    if L.store_dtype!=torch.bfloat16 or not __debug__:
        raise ValueError('Use a BF16 parent and run without -O')
    protect=reproduce.load('examples/lesson.json')['protect']
    doc=dict(model=lock['repo'],revision=lock['revision'],torch=str(torch.__version__),
             threads=torch.get_num_threads(),fixture=reproduce.sha('examples/phrasing.json'),
             guards=reproduce.sha('examples/lesson.json'),cases=[])
    L.reply(protect[0]['q'])
    for case in reproduce.load('examples/phrasing.json'):
        trial=compare(L,case,protect)
        doc['cases'].append(trial)
        bench.save(out,doc)
        print(trial['term'],round(trial['seconds'],2),trial['score'],trial['net'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    if a.out.exists() or a.out.is_symlink() or a.out.suffix!='.json' or a.out.resolve().is_relative_to(a.model.resolve()):
        p.error('Choose a new JSON file outside model')
    main(a.model,a.out)
