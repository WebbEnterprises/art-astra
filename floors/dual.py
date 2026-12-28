"""Weighted-rival lower bounds on coordinate count, with tail accounting."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def shortlist(A, blocks, n):
    """Reference implementation. A[rows, coordinates]. Retain union of per-row tops."""
    A=np.asarray(A,float)
    blocks=np.asarray(blocks)
    keep=np.zeros(A.shape[1],bool)
    tail={}
    for b in np.unique(blocks):
        ix=np.flatnonzero(blocks==b)
        if n:
            keep[ix[np.argsort(-abs(A[:,ix]),axis=1)[:,:n].ravel()]]=True
        miss=ix[~keep[ix]]
        tail[int(b)]=(len(miss),abs(A[:,miss]).max(axis=1,initial=0))
    return A[:,keep],blocks[keep],tail


def certify(A, c, blocks, tail, k, cap=.08, distinct=False):
    """Attempt to EXCLUDE <= k writes. Missing proof is inconclusive.

    A[rows,coordinates], c[rows], blocks[coordinates].
    tail[b]=(number omitted, vector of upper bounds on omitted abs slopes).
    Include ALL omitted blocks. Set distinct=True for <=1 write per block.
    """
    A,c,B=np.asarray(A,float),np.asarray(c,float),np.asarray(blocks,int)
    if A.shape!=(len(c),len(B)) or k<1 or cap<=0 or not len(c):
        raise ValueError("bad dimensions or budget")
    columns=[];groups=[];weights=[];lookup={}
    def add(col,b,mult):
        if not distinct or b not in lookup:
            lookup[b]=len(weights)
            weights.append(1 if distinct else mult)
        j=lookup[b]
        columns.append(col)
        groups.append(j)
    for col,b in zip(A.T,B):
        add(col,b,1)
        columns.append(-col)
        groups.append(groups[-1])
    for b,(n,u) in tail.items():
        u=np.asarray(u,float)
        if u.shape!=c.shape or (u<0).any() or int(n)!=n or n<0:
            raise ValueError("invalid omitted-coordinate envelope")
        if n:
            add(u,int(b),min(k,int(n)))
    R=len(c)
    V=R+1+len(weights)
    # z_j >= signed coordinate benefit - theta, for each member of group j.
    C=np.asarray(columns,float).reshape(-1,R)*cap
    i,j=np.nonzero(C)
    ids=np.arange(len(C))
    M=coo_matrix((np.r_[C[i,j],-np.ones(2*len(C))],
                  (np.r_[i,ids,ids],np.r_[j,np.full(len(C),R),R+1+np.array(groups,int)])),
                 shape=(len(C),V)).tocsr()
    res=linprog(np.r_[-c,k,weights],M,np.zeros(len(C)),
                A_eq=np.r_[np.ones(R),np.zeros(V-R)][None],b_eq=[1.],method="highs-ds")
    if not res.success:
        raise RuntimeError(res.message)
    y=np.maximum(res.x[:R],0.)
    # Recheck LP witness with exact dyadic arithmetic on the supplied floats.
    from fractions import Fraction as Q
    q=[Q(float(v)) for v in y]
    def dot(x):
        return sum(a*Q(float(v)) for a,v in zip(q,x))
    req=dot(c)
    best=[Q(0)]*len(weights)
    for col,j in zip(columns,groups):
        best[j]=max(best[j],dot(col))
    left=k
    gain=Q(0)
    for v,n in sorted(zip(best,weights),reverse=True):
        gain+=min(left,n)*v
        left-=min(left,n)
        if not left:
            break
    upper=gain*Q(float(cap))
    return dict(excluded=bool(req>upper),demand=float(req),upper=float(upper),
                prices=y.tolist(),budget=int(k),distinct=bool(distinct))


def demo():
    # Predeclared check: the two rivals alone need 3 and 2, combined prices exclude 4.
    # One block of modest entries vs two sparse high-gain blocks.
    A=np.array([[1,1,1,0,0,0,.05,.03],[0,0,0,1,1,1,.05,.03]])
    B=np.array([0,1,2,3,4,5,6,7])
    c=np.array([.204,.13])
    a,b,t=shortlist(A,B,1)
    for k in [4,5]:
        r=certify(a,c,b,t,k)
        assert r["excluded"]==(k==4)
        print("pooled",r)
    # One block needs five equal contributions; two other blocks need one each.
    A=np.array([[1]*5+[3,3,.02,.01],[1]*5+[3,3,.01,.02]],float)
    B=np.array([0]*5+[1,2,1,2])
    c=[.35,.35]
    for ids,distinct,k in [([0],False,4),([0],False,5),([0,1,2],True,1),([0,1,2],True,2)]:
        mask=np.isin(B,ids)
        a,b,t=shortlist(A[:,mask],B[mask],1)
        r=certify(a,c,b,t,k,distinct=distinct)
        assert r["excluded"]==(k==(1 if distinct else 4))
        print(ids,r)
    # Omitted win: ignoring a hidden slope would incorrectly exclude one.
    assert not certify([[1]],[.15],[0],{0:(1,[2])},1)["excluded"]
    # Predeclared independent checks: no exclusions of planted solutions,
    # 3 seeds × 20 draws using both support policies on truncated banks.
    for s in (103,104,105):
        rng=np.random.default_rng(s)
        for _ in range(20):
            B=np.repeat(np.arange(5),6)
            A=rng.normal(size=(5,len(B)))
            d=np.zeros(len(B))
            d[np.arange(3)*6+rng.integers(0,6,3)]=rng.uniform(-.079,.079,3)
            c=A@d-rng.uniform(0,.003,5)
            a,b,t=shortlist(A,B,1)
            for distinct in (False,True):
                assert not certify(a,c,b,t,3,distinct=distinct)["excluded"]
        print("passed",s,40)


if __name__=="__main__":
    demo()
