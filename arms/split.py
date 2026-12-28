"""Across-block one-coordinate-per-block challenger. Down projections, CPU only."""
import contextlib
import numpy as np
import torch
from arms import precision as P
from floors.sparse import limits
from art_server.duet_trainer_v11 import method as M

def gather(L,F,per=6):
    """Pick a shortlist in each block. Keep raw sensitivity for each active shortfall."""
    blocks=[]; ids=[]; columns=[]; weights=[]
    for b in range(L.nb):
        pool=[]
        for owner,pos,r,m,g,x in F:
            if owner!=0 or m>=.045:continue
            pool.extend((g[b].T@x[b]).abs().flatten().topk(per).indices.tolist())
        u=torch.tensor(list(dict.fromkeys(pool)),dtype=torch.long)
        if not len(u): continue
        r,c=u//L.d_in,u%L.d_in
        columns.append(torch.stack([(g[b][:,r]*x[b][:,c]).sum(0) for *_,g,x in F],1))
        blocks.extend([b]*len(u));ids.extend(u.tolist())
        weights.append(L.dp(b).weight.detach().flatten()[u])
    if not blocks:return
    return np.array(blocks),np.array(ids),torch.cat(columns).double().numpy(),torch.cat(weights).double().numpy(),np.array([f[3] for f in F])

def make_entry(L,b,j,w,d):
    return dict(b=int(b),index=int(j),row=int(j//L.d_in),col=int(j%L.d_in),before=float(w),value=float(w+d),delta=float(d))

def plan(L,bank,kind='split',slack=.045,count=5):
    """Search both signs, including cancellation. Least equal-amplitude push on each ray.
    Rounding and network curvature mean all survivors still need exact checks."""
    if bank is None:return []
    B,J,A,W,m=bank;need=slack-m
    if max(need)<=0:return []
    if kind=='single':
        pairs=np.arange(len(B))[:,None]
    else:
        i,j=np.triu_indices(len(B),1)
        use=(B[i]!=B[j]) if kind=='split' else (B[i]==B[j])
        pairs=np.stack([i[use],j[use]],1)
    # Pick the orientation that helps the tightest constraint.
    pivot=need.argmax()
    choices=[]
    for second in ([1] if kind=='single' else [1,-1]):
        s=np.ones(pairs.shape);s[:,-1]=second
        R=(A[pairs]*s[:,:,None]).sum(1)
        orient=np.where(R[:,pivot]>=0,1.,-1.)
        R*=orient[:,None];s*=orient[:,None]
        ratio=np.divide(need,R,out=np.zeros_like(R),where=R!=0)
        lo=np.where(R>0,ratio,0).max(1)
        hi=np.where(R<0,ratio,np.inf).min(1)
        good=(lo<=np.minimum(hi,.08))&~((R==0)&(need>0)).any(1)
        for k in np.flatnonzero(good):
            choices.append((lo[k],pairs[k],s[k]))
    choices.sort(key=lambda r:r[0]);res=[];seen=set()
    l,h=limits(W,.08)
    for size,pair,sign in choices:
        key=tuple(B[pair])
        if key in seen:continue
        d=L.round_w(torch.tensor(W[pair]+sign*size,dtype=torch.float32)).double().numpy()-W[pair]
        d=np.maximum(l[pair],np.minimum(h[pair],d))
        if not (d!=0).all():continue
        predicted=m+d@A[pair]
        if predicted.min()<=0:continue
        res.append(dict(kind=kind,patch=[make_entry(L,B[z],J[z],W[z],v) for z,v in zip(pair,d)],
            peak=float(abs(d).max()),norm=float(np.linalg.norm(d)),predicted=float(predicted.min()),slack=slack))
        seen.add(key)
        if len(res)>=count:break
    return res

@contextlib.contextmanager
def preview(L,patch):
    """Every trial has a private scope. Restore the parent on exceptions too."""
    if len({(q['b'],q['index']) for q in patch})!=len(patch):raise ValueError('duplicate')
    with contextlib.ExitStack() as stack:
        for a in patch:
            i=torch.tensor([a['index']]);b=a['b']
            if float(L.dp(b).weight.detach().flatten()[i].item())!=a['before']:raise ValueError('stale plan')
            stack.enter_context(P.trial(L,b,(i,torch.tensor([a['delta']]))))
        yield

def scan(L,rows,log):
    Q,F,raw=P.trace(L,rows)
    bank=gather(L,F)
    log.update(leads=raw,pool=len(bank[0]) if bank else 0,slates={})
    for kind in ['single','same','split']:
        options=plan(L,bank,kind)
        # Reserve a higher target margin to counter local prediction error.
        for space in [.16,.4]:
            options+=plan(L,bank,kind,space,2)
        log['slates'][kind]=options
    return log['slates']

def install(L,patch):
    # Validate the entire proposal on the current parent before committing any part.
    with preview(L,patch):pass
    for a in patch:
        P.commit(L,a['b'],(torch.tensor([a['index']]),torch.tensor([a['delta']])))

def floors(L,F):
    """Per-rival lower bounds. Continuous ±.08 is a relaxation of legal BF16.
    Failure over the whole matrix excludes the smaller budget only on this tangent."""
    checks=[]
    for owner,t,r,m,g,x in F:
        if owner or m>=0:continue
        top=[]
        for b in range(L.nb):
            z=(g[b].T@x[b]).flatten()
            v,j=z.abs().topk(min(64,z.numel()))
            top.append([(float(y)*.08,b,int(i),int(np.sign(q))) for i,y,q in zip(j.tolist(),v.tolist(),z[j].tolist())])
        def assess(rank):
            s=np.cumsum([c[0] for c in rank],dtype=float);gap=-m
            k=int(np.searchsorted(s,gap-1e-5))+1
            return dict(floor=k,exhausted=k>len(rank),top8=rank[:8],cumulative=s[:8].tolist())
        checks.append(dict(token=t,rival_order=r,gap=-m,all=assess(sorted(sum(top,[]),reverse=True)[:64]),
              one_per_block=assess(sorted([row[0] for row in top],reverse=True)),
              same_block=min(assess(row)['floor'] for row in top)))
    return checks
