"""One scalar per step. Recompute the gradient on the changed model before choosing again."""
import time,contextlib,bench
import numpy as np
import torch
from arms import precision as P,split as S
from floors.sparse import limits,bf
from art_server.duet_trainer_v11 import method as M

def shortlist(L,bank,F,used,cap=.08,aim=.045):
    """Maximize worst slack, then minimize movement. Solve per scalar, not by block average."""
    if bank is None:return []
    B,J,A,W,m=bank
    # Preserve positive path room on active guard rows, with a small reserve.
    want=np.array([aim if f[0]==0 else min(.02,max(0.,f[3])) for f in F])
    z=m-want
    l,h=limits(W,cap)
    # Concave piecewise-linear minimum of affine functions. Its maximum is at a
    # box endpoint, an intersection, or the first point that attains the target.
    candidates=[l,h,np.zeros(len(l))]
    for j in range(len(z)):
        candidates.append(np.divide(-z[j],A[:,j],out=np.zeros_like(l),where=A[:,j]!=0))
        if len(z)<=32:
            for k in range(j):
                a=A[:,j]-A[:,k]
                candidates.append(np.divide(z[k]-z[j],a,out=np.zeros_like(l),where=a!=0))
    d=np.clip(np.array(candidates).T,l[:,None],h[:,None])
    d=np.concatenate([bf(W[:,None]+d,rounding)-W[:,None] for rounding in (np.floor,np.ceil)],axis=1)
    d=d.clip(l[:,None],h[:,None])
    score=np.full_like(d,np.inf)
    for j,a in enumerate(A.T):
        score=np.minimum(score,z[j]+a[:,None]*d)
    score=np.minimum(0.,score)
    score[abs(d)<1e-12]=-np.inf
    # One best scalar per candidate block. Tiny differences on the boundary may be numerical.
    results=[]
    for b in sorted(set(B)-set(used)):
        sel=np.flatnonzero(B==b)
        best=score[sel].max()
        if best<=min(0.,min(z))+1.e-7:continue
        hits=np.where(score[sel]>=best-1e-9)
        j=np.argmin(abs(d[sel[hits[0]],hits[1]]))
        n=sel[hits[0][j]];step=d[n,hits[1][j]]
        results.append(dict(**S.make_entry(L,b,J[n],W[n],step),slack=float(best)))
    return sorted(results,key=lambda a:(-a['slack'],abs(a['delta'])))

def search(L,row,old,guards,report,cap=.08,max_steps=5,notify=None):
    """Commit nothing here. A branch preserves each preceding step while it is extended.
    Moved rows trigger a new trace. Omit them from old if they are the repair target itself."""
    if not 0<cap<=.08:raise ValueError("cap outside ART range")
    result=report.setdefault('steps',[]); report['settled']=False
    used=[];moves=[];work=list(guards); seen=set()
    start=time.perf_counter()
    with contextlib.ExitStack() as stack:
        for _ in range(min(max_steps,L.nb)):
            Q,F,raw=P.trace(L,[row,*work]); del Q
            if not used and report.get('audit_bound'):
                from floors.model_bounds import bounds
                report['bounds']=bounds(L,F,cap)
            bank=S.gather(L,F); options=shortlist(L,bank,F,used,cap); del F
            record=dict(target_before=min(x['lead'] for x in raw if x['owner']==0),
                        first_gap=next((x for x in raw if x['owner']==0 and x['lead']<=0),None),
                        ranked=options,used=list(used))
            if not options:
                record['review']='No predicted progress in fresh blocks. Reconsider previous sites and aim.'
                result.append(record);break
            p=options[0];stack.enter_context(S.preview(L,[p]));moves.append(p)
            used.append(p['b']);record['pick']=p
            bank=M.Bank(L,P.plain(L).fast,[row,*work],[0],exact=True)
            record['after']=bank.first
            hit,text=P.test_it(L,row);record.update(says=text,hit=hit)
            # Reread the explicit guard every step. Full bank once the answer lands.
            badguard=[g['q'] for g in work if not P.test_it(L,g)[0]]
            out=bench.still(L,old) if hit and old else ([] if hit else None)
            record.update(moved=out,guard_out=badguard)
            result.append(record)
            if hit and not out and not badguard:
                report['settled']=True;break
            if badguard or out:
                record['review']=dict(keep=moves.copy(),named=out,exclude_blocks=used.copy(),
                    action='add new guard rows and remeasure, test deletions before keeping')
                for i in out or []:
                    if i in seen:continue
                    seen.add(i);work.append(M.row_of(L,old[i],old[i]['tokens']))
            if notify:notify(report)
    report.update(patch=moves,seconds=time.perf_counter()-start)
    return moves

def reduce(L,row,old,guards,patch,log):
    """Try removing each proposed adjustment with the others in place. Keep the trial history."""
    now=patch[:]; log['deletions']=[]
    for a in sorted(patch,key=lambda a:abs(a['delta'])):
        smaller=[b for b in now if b!=a]
        with S.preview(L,smaller):
            ans=bench.ask(L,[row,*guards],True)
            good=all(z['right'] for z in ans)
            bad=bench.still(L,old) if good and old else ([] if good else None)
        log['deletions'].append(dict(remove=a['b'],answers=[z['text'] for z in ans],out=bad))
        if bad==[]:now=smaller
    log['reduced']=now
    return now
