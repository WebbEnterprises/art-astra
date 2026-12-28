"""Exhaustive one- and two-coordinate BF16 feasibility in a candidate pool.

The solver uses integer arithmetic for comparison and grid intersection.
It never mutates weights. A certified exclusion is local to the specified
pool, coefficients, rows, cap and block. Verify the actual model afterwards.
"""
from bisect import bisect_left, bisect_right
from functools import lru_cache
import math
import numpy as np

SCALE = 1 << 133  # one unit is the smallest positive BF16 subnormal


@lru_cache(maxsize=1)
def _grid():
    # Every finite, nonnegative BF16 number in integer units, then mirror.
    pos = list(range(128))
    for shift in range(254):
        pos.extend(m << shift for m in range(128,256))
    return [-p for p in pos[:0:-1]] + pos


def _as_numpy(x):
    if hasattr(x, "detach"):
        x=x.detach().cpu()
        if str(x.dtype)=="torch.bfloat16":
            x=x.float()
        x=x.numpy()
    return np.asarray(x)


def _dyadic(x):
    n,d=float(x).as_integer_ratio()
    return n,d.bit_length()-1


def _dot(g,x):
    # Exact dot product of binary floating-point inputs as n / 2**e.
    n=e=0
    for a,b in zip(g,x):
        if a==0 or b==0:
            continue
        u,s=_dyadic(a)
        v,t=_dyadic(b)
        j=s+t
        if j>e:
            n <<= j-e
            e=j
        n+=(u*v) << (e-j)
    return n,e


def _row(coeffs,c):
    n,e=_dyadic(c)
    emax=max([e]+[p for _,p in coeffs])
    # Coefficients share one denominator. The increment unit is 2^-133.
    return [m << (emax-p) for m,p in coeffs], n << (emax-e+133)


def _domain(w,rad,grid):
    n,e=_dyadic(w)
    if e>133:
        raise ValueError("starting weight is not representable in BF16")
    t=n << (133-e)
    i=bisect_left(grid,t)
    if i>=len(grid) or grid[i]!=t:
        raise ValueError("starting weight is not representable in BF16")
    return t,bisect_left(grid,t-rad),bisect_right(grid,t+rad)-1,i


def _restrict(grid,t,L,R,ineq):
    """Intersect L..R with a*d >= c, using integer ceilings and floors."""
    low,high=grid[L]-t,grid[R]-t
    for a,c in ineq:
        if a>0:
            low=max(low,-((-c)//a))
        elif a<0:
            high=min(high,c//a)
        elif c>0:
            return None
        if low>high:
            return None
    L=bisect_left(grid,t+low,L,R+1)
    R=bisect_right(grid,t+high,L,R+1)-1
    return (L,R) if L<=R else None


def _project(rows,low,high):
    """Eliminate the second real variable. This only prunes the search."""
    pos=[(0,1,low)]
    neg=[(0,-1,-high)]
    for a,b,c in rows:
        if b>0:
            pos.append((a,b,c))
        elif b<0:
            neg.append((a,b,c))
        else:
            yield a,c
    for a,b,c in pos:
        for A,B,C in neg:
            yield b*A-B*a,b*C-B*c


def _pair(grid,left,right,rows):
    t,L,R,zero=left
    u,l,r,origin=right
    if len(rows)<=32:
        z=_restrict(grid,t,L,R,_project(rows,grid[l]-u,grid[r]-u))
        if z is None:
            return None
        L,R=z
    stack=[(L,R,l,r)]
    while stack:
        L,R,l,r=stack.pop()
        # Any legal completion must lie inside these relaxed intervals.
        x0,x1=grid[L]-t,grid[R]-t
        y=_restrict(grid,u,l,r,((b,c-max(a*x0,a*x1)) for a,b,c in rows))
        if y is None:
            continue
        l,r=y
        y0,y1=grid[l]-u,grid[r]-u
        x=_restrict(grid,t,L,R,((a,c-max(b*y0,b*y1)) for a,b,c in rows))
        if x is None:
            continue
        L,R=x
        # Try the entry closest to the original, then split the remainder.
        pivot=max(L,min(R,zero))
        d=grid[pivot]-t
        y=_restrict(grid,u,l,r,((b,c-a*d) for a,b,c in rows))
        if y is not None:
            return pivot,max(y[0],min(y[1],origin))
        for low,high in ((L,pivot-1),(pivot+1,R)):
            if low<=high:
                mid=(low+high)//2
                if mid<high:
                    stack.append((mid+1,high,l,r))
                stack.append((low,mid,l,r))
    return None


def _engine(w,lin,index,cap,max_k):
    if not math.isfinite(cap) or cap<0 or max_k not in (1,2):
        raise ValueError("requires finite nonnegative cap and max_k=1 or 2")
    n,e=_dyadic(cap)
    radius=(n*SCALE)>>e
    grid=_grid()
    dom=[_domain(v,radius,grid) for v in w]
    out=dict(ok=False,index=np.empty(0,dtype=np.int64),delta=np.empty(0),value=np.empty(0),
             lower=max_k+1,checked_one=0,checked_two=0,pool=len(w))
    def finish(loc,chosen):
        vals=np.asarray([grid[j]/SCALE for j in chosen])
        ids=np.asarray(loc,dtype=np.int64)
        out.update(ok=True,index=index[ids],value=vals,delta=vals-w[ids],lower=len(loc))
        return out
    if all(c<=0 for _,c in lin):
        return finish([],[])
    for i,(t,L,R,zero) in enumerate(dom):
        out["checked_one"]+=1
        v=_restrict(grid,t,L,R,((a[i],c) for a,c in lin))
        if v is not None:
            return finish([i],[max(v[0],min(v[1],zero))])
    if max_k==2:
        for i in range(len(w)):
            for j in range(i+1,len(w)):
                out["checked_two"]+=1
                found=_pair(grid,dom[i],dom[j],[(a[i],a[j],c) for a,c in lin])
                if found is not None:
                    return finish([i,j],found)
    return out


def solve_linear(w,A,c,cap=.08,max_k=2):
    """Exact for supplied finite binary64 coefficients, with A d >= c."""
    w,A,c=(np.asarray(v,dtype=float) for v in (w,A,c))
    if w.ndim!=1 or c.ndim!=1 or A.shape!=(len(c),len(w)):
        raise ValueError("expected w[n], A[m,n], c[m]")
    return _engine(w,[_row([_dyadic(v) for v in row],k) for row,k in zip(A,c)],
                   np.arange(len(w)),cap,max_k)


def solve(W, rows, index, cap=.08, max_k=2):
    """Exact for the dot products of supplied binary-valued factors.

    Each row (g[P,out],x[P,in],need) requires sum_p g[p] @ D @ x[p] >= need.
    Pass an ordered list of flat coordinate indices. For the first feasible
    support of smallest size, apply absolute BF16 values in result['value'].
    In a near-exact cancellation even FP64 deltas may lose low bits.
    """
    if len(W.shape)!=2:
        raise ValueError("a matrix is required")
    index=_as_numpy(index)
    if index.ndim!=1 or (len(index) and index.dtype.kind not in "iu"):
        raise ValueError("flat integer positions required")
    index=np.asarray(list(dict.fromkeys(index.tolist())),dtype=np.int64)
    if len(index)>256:
        raise ValueError("limit shortlist to 256, or explicitly use solve_linear")
    if len(index) and (index.min()<0 or index.max()>=math.prod(W.shape)):
        raise IndexError("candidate outside the weight matrix")
    width=W.shape[1]
    I,J=np.divmod(index,width)
    w=_as_numpy(W[I,J]).astype(np.float64)
    linear=[]
    for g,x,c in rows:
        g=np.atleast_2d(_as_numpy(g))
        x=np.atleast_2d(_as_numpy(x))
        if len(g)!=len(x) or (g.shape[1],x.shape[1])!=tuple(W.shape):
            raise ValueError("row shape mismatch")
        coeffs=[_dot(g[:,i],x[:,j]) for i,j in zip(I,J)]
        linear.append(_row(coeffs,c))
    return _engine(w,linear,index,cap,max_k)
