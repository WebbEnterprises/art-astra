"""Calculate upper envelopes over every omitted weight in every down projection."""
import torch
import numpy as np
from floors.dual import certify

def bounds(L,F,cap=.08,width=8,budgets=range(1,6)):
    # A necessary subset. Keep the losing rows plus near-winning active rows.
    if not F or not any(f[3]<0 for f in F):return []
    F=[f for f in F if f[3]<.4][:16]
    if not F:return []
    groups=[];A=[];tails={}
    for b in range(L.nb):
        # Produce each entire float32 slope row once to give every discarded
        # coordinate a valid bound. Never keep full gradients across blocks.
        mat=torch.stack([(g[b].T@x[b]).flatten() for *_,g,x in F])
        v,i=mat.abs().topk(width,dim=1)
        idx=i.flatten().unique()
        groups.extend([b]*len(idx));A.append(mat[:,idx].numpy().copy())
        tails[b]=(mat.shape[1]-len(idx),v[:,-1].numpy().copy())
        del mat
    A=np.concatenate(A,axis=1)
    c=-np.array([f[3] for f in F],dtype=float)
    ans=[]
    for distinct in (False,True):
        for k in budgets:
            res=certify(A,c,groups,tails,k,cap=cap,distinct=distinct)
            ans.append(res)
            if not res['excluded']:break
    return ans
