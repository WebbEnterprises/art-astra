"""Block 23 exhaustive single-coordinate filter, then a restricted pairs search.
Evaluates public Test A prompts only. This is a diagnostic, not a settled edit."""
import run,bench,pilot,sys,os,time
import torch, numpy as np
from research.screen import capture_qwen
from floors.sparse import bf
from floors import pairs

def singles(w,factors,cap=.08):
    """Find all coordinates meeting the specified rows. First restrict by
    the toughest failing row. Scan all entries in tiles, then intersect
    every other row at surviving entries, finally fit to the BF16 grid."""
    def cond(row):
        a,x,c=row
        return c/max(1.e-35,float(a.abs().max()*x.abs().max()))
    ordered=sorted(factors,key=cond,reverse=True)
    a,x,c=ordered[0]
    if c<=0:return dict(status='zero',viable=0),[]
    width=w.shape[1]
    count=0;found=[];eligible=0
    for start in range(0,len(a),64):
        A=a[start:start+64,None].double()*x[None].double()
        r,s=(A.abs()*(cap+1.e-12)>=c-1.e-10).nonzero(as_tuple=True)
        if not len(r):continue
        count+=len(r);r+=start
        lo=torch.full((len(r),),-cap,dtype=torch.float64);hi=-lo
        for u,v,rhs in ordered:
            B=u[r].double()*v[s].double()
            lo=torch.where(B>0,torch.maximum(lo,rhs/B),lo)
            hi=torch.where(B<0,torch.minimum(hi,rhs/B),hi)
            if rhs>0:hi[B==0]=-1
        old=w[r,s].double().numpy()
        low=lo.numpy();high=hi.numpy()
        z=np.where(low>0,bf(old+low,np.ceil),bf(old+high,np.floor))
        ok=(z-old>=low)&(z-old<=high)&(low<=high)
        eligible+=int(ok.sum())
        for j in np.argsort(np.where(ok,abs(z-old),np.inf))[:8]:
            if ok[j]:found.append((float(abs(z[j]-old[j])),int(r[j])*width+int(s[j]),float(z[j])))
    result=dict(status='candidates' if eligible else 'none',matrix_size=w.numel(),min_abs_continuous=cond(ordered[0]),after_first_row=count,viable=eligible)
    return result,sorted(found)

@torch.no_grad()
def check(L,it):
    w=L.dp(23).weight.detach()
    target=L.target_ids('A',it['term'])
    h,x,_,y=capture_qwen(L,[dict(q=it['q'],tokens=target)])
    h=torch.from_numpy(h);x=torch.from_numpy(x)
    y=torch.tensor(y); idx=torch.arange(len(y))
    z=L.logits_of(L.dec.norm(h));rms=(h.square().mean(1)+L.dec.norm.eps).sqrt()
    gamma=L.dec.norm.weight+1.
    if (z.argmax(1)==y).all():return dict(status='zero')
    rivals=z.clone();rivals[idx,y]=-torch.inf
    pairs_={(t,int(r)) for t,rs in enumerate(rivals.topk(4).indices) for r in rs}
    def rows():
        return [((L.head_w[y[t]]-L.head_w[r])*gamma/rms[t],x[t],
                  float(z[t,r]-z[t,y[t]])+.002) for t,r in sorted(pairs_)]
    def compare(ix,v):
        ii=torch.tensor(ix);val=torch.tensor(v)
        a=ii//L.d_in;b=ii%L.d_in
        before=w[a,b].clone()
        assert torch.equal(L.round_w(val),val) and (val.double()-before.double()).abs().max()<=.08
        hk=h.clone();hk.index_add_(1,a,x[:,b]*(val-before))
        logits=L.logits_of(L.dec.norm(hk));worst=logits.clone();worst[idx,y]=-torch.inf
        gap=logits[idx,y]-worst.amax(1)
        if (gap<=0).any():
            for t in (gap<=0).nonzero().flatten().tolist():pairs_.add((t,int(worst[t].argmax())))
            return None
        w[a,b]=val
        try: rep=L.reply(it['q'])
        finally:w[a,b]=before
        return dict(indices=ii.tolist(),row=a.tolist(),column=b.tolist(),old=before.tolist(),value=val.tolist(),says=rep['text'],greedy_exact=bool(rep['stop'] and rep['tokens']==target),lead=float(gap.min()))
    history=[];trial=None;attempt='not searched'
    for _ in range(6):
        F=rows()
        s,opts=singles(w,F)
        history.append(s)
        if opts:
            _,j,v=opts[0]
            trial=compare([j],[v])
            if trial:break
        else:
            failing=[(g,u,c) for g,u,c in F if c>0]
            if s['min_abs_continuous']>.16:
                attempt='two excluded by continuous cap on one row';break
            demand=sum(c*(g[:,None]*u[None,:]) for g,u,c in failing)
            ix=demand.abs().flatten().topk(32).indices
            answer=pairs.solve(w,F,ix)
            attempt=dict(ok=bool(answer['ok']),checked_one=int(answer['checked_one']),checked_two=int(answer['checked_two']))
            if not answer['ok']:break
            trial=compare(list(map(int,answer['index'])),list(map(float,answer['value'])))
            if trial:break
    return dict(history=history,attempt=attempt,trial=trial,rows=len(pairs_),target=L.tok.decode(target),start=float((z[idx,y]-rivals.amax(1)).min()))
