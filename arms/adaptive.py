"""One/two-weight challenger for short replies and optional review of a proposed patch.
Use on an isolated, single-writer model. The parent is always restored after previews.
This module does not patch the server. Dependencies are described in README.
"""
import time
import torch
import bench
from arms import precision as P
import joint
from art_server.duet_trainer_v11 import method as M

def inspect_patch(L,b,patch,verify):
    """Check the two one-weight ablations before accepting a pair.
    verify() reads the target AND previously correct replies on this copy.
    It must return (target_is_correct, newly_moved_indices).
    Every interesting trial is returned, including those needing more work.
    """
    ix,d=patch
    if len(ix)!=len(d) or len(ix)==0 or len(torch.unique(ix))!=len(ix):
        raise ValueError('an edit requires distinct coordinates')
    if not torch.isfinite(d).all() or (d.abs()>.08).any() or (d==0).any():
        raise ValueError('expected nonzero, legal, rounded increments')
    trials=[]
    candidates=[torch.arange(len(ix))]
    if len(ix)==2: candidates=[torch.tensor([0]),torch.tensor([1]),*candidates]
    for sub in candidates:
        p=ix[sub],d[sub]
        with P.trial(L,b,p):
            hit,bad=verify()
        trials.append(dict(block=b,index=p[0].tolist(),delta=p[1].tolist(),ok=bool(hit),out=list(bad)))
    good=sorted([e for e in trials if e['ok'] and not e['out']],key=lambda e:(len(e['index']),sum(d*d for d in e['delta'])))
    return dict(trials=trials,best=good[0] if good else None,
                reviews=[P.review_plan(dict(block=b,k=len(e['index']),out=e['out']),range(L.nb)) for e in trials if e['ok'] and e['out']])

def challengers(L,row,log):
    Q,F,raw=P.trace(L,[row]);log['leads']=raw
    if not F:return
    pools={b:joint.rank(L,F,b) for b in range(L.nb)}
    log['steps']=[]
    for k in (1,2):
        E={}
        for b,f in pools.items():
            if f is None:continue
            res=joint.pairs.solve(L.dp(b).weight.detach(),f[0],f[1],max_k=k)
            if not res['ok'] or len(res['index'])!=k:continue
            ix=torch.tensor(res['index'],dtype=torch.long)
            d=torch.tensor(res['value'],dtype=torch.float32)-L.dp(b).weight.detach().flatten()[ix]
            if torch.equal(L.round_w(L.dp(b).weight.detach().flatten()[ix]+d)-L.dp(b).weight.detach().flatten()[ix],d):
                E[b]=(ix,d)
        for mode,proposals in [('edge',E),('limit',{b:joint.rounded(L,b,ix,.08*d.sign()) for b,(ix,d) in E.items()})]:
            low=P.evaluate(Q,proposals)
            log['steps'].append(dict(mode=mode,k=k,suffix=low))
            for b in sorted([b for b in proposals if low[b]>.001],key=lambda b:float(proposals[b][1].norm())):
                yield b,proposals[b]
