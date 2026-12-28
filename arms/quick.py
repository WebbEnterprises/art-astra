"""Optional fast first-token screen. A miss returns to complete path tracing.
No answer can be accepted on the first-token score alone."""
import time
import torch
import numpy as np
from arms import dot_resolver as R,split as S
from floors.sparse import limits
from direct_search import intervals
from art_server.duet_trainer_v11 import method as M


def one_sweep(L,items,doc,aim,cap):
    """Use the nearest first token of each target against its strongest competitor.
    A single reverse sweep computes one independent gradient per prompt."""
    t=time.perf_counter()
    routes=[]
    for item in items:
        s=item['term'].strip()
        s=s[:1].upper()+s[1:]
        routes.append(list(dict.fromkeys(L.tok.encode(a,add_special_tokens=False)[0] for a in [s,' '+s])))
    ids=[L.encode(i['q']) for i in items]
    k=max(map(len,ids))
    src=torch.tensor([v+[v[-1]]*(k-len(v)) for v in ids])
    X,Z={},{}
    def tap(b):
        def keep(module,args,out):
            X[b]=args[0].detach()
            Z[b]=torch.zeros_like(out,requires_grad=True)
            return out+Z[b]
        return keep
    with torch.enable_grad(),M.hooked([(L.dp(b),tap(b)) for b in range(L.nb)]):
        y=L.hidden(src)[torch.arange(len(items)),torch.tensor([len(v)-1 for v in ids])]
        logits=L.logits_of(y.detach())
        pairs=[]
        for z,opts in zip(logits,routes):
            if int(z.argmax()) in opts:
                doc['skip']='one first token already correct'
                return []
            pairs.append((max(opts,key=lambda j:z[j].item()),int(z.argmax())))
        pos=torch.tensor(pairs)
        base=logits.gather(1,pos)
        gap=(base[:,0]-base[:,1]).tolist()
        narrow=(L.head_w[pos]@y[:,:,None])[:,:,0]
        if L.head_b is not None:narrow=narrow+L.head_b[pos]
        if L.softcap:narrow=torch.tanh(narrow/L.softcap)*L.softcap
        grads=torch.autograd.grad((narrow[:,0]-narrow[:,1]).sum(),[Z[b] for b in range(L.nb)])
    doc.update(forwards=1,backwards=1,seconds_trace=time.perf_counter()-t,first_gap=gap,pairs=pairs)
    F=[(i,0,0,m,[g[i,:len(ids[i])] for g in grads],[X[b][i,:len(ids[i])] for b in range(L.nb)])
       for i,m in enumerate(gap)]
    # All paths are required. The worst deficit is a necessary filter for each solution.
    pivot=int(np.argmin(gap))
    found=[]
    for b in range(L.nb):
        ix=R._reachable(F,[[pivot]],b,aim,cap)
        for j in ix.split(4096):
            if not len(j):continue
            r,c=j//L.d_in,j%L.d_in
            A=torch.stack([(g[b][:,r].double()*x[b][:,c].double()).sum(0) for *_,g,x in F]).numpy()
            w=L.dp(b).weight.detach().flatten()[j].double().numpy()
            lo,hi=limits(w,cap)
            ok,d,_=intervals(A,np.array(gap),range(len(F)),w,lo,hi,aim)
            for a in np.flatnonzero(ok):
                p=S.make_entry(L,b,int(j[a]),w[a],d[a])
                found.append(dict(patch=p,worst=float((gap+A[:,a]*d[a]).min())))
    doc.update(seconds=time.perf_counter()-t,sites=len(found))
    return found
