"""Variable-support ART. Released for experiments. Only down projections are writable."""
import contextlib, time
from types import SimpleNamespace
import torch
import numpy as np
from scipy.optimize import linprog
from art_server.duet_trainer_v11 import method as M, allblocks as AB
from art_server.engine.learner import grade
from floors.sparse import limits, on_grid

CAP = .08
def plain(L):
    return SimpleNamespace(L=L, fast=lambda *a:contextlib.nullcontext(), words=lambda *a:None)

def rows_for(L,it):
    texts=[]
    for text in [it["term"][:1].upper()+it["term"][1:],it["term"],*it["forms"][:2]]:
        for t in (text,text[:1].upper()+text[1:]):
            if t not in texts and grade(dict(text=t,stop=True),it["forms"],it["rivals"])["hit"]:texts.append(t)
    return [M.row_of(L,it,L.tok.encode(t,add_special_tokens=False)) for t in texts[:4]]

def choose(L,it):
    choices=rows_for(L,it)
    if not choices: raise ValueError("No accepted target form. Check lesson key.")
    if len(choices)==1:return choices[0],[]
    bank=M.Bank(L,plain(L).fast,choices,[0],exact=True)
    return choices[int(np.argmax(bank.first))],bank.first

def trace(L,rows,save=None):
    """One forward graph for all blocks. Keep first two rival inequalities for low leads."""
    Q=AB.All(plain(L),rows); bank=Q.one
    assert len(bank.B)==1
    X,Z={},{}
    def tap(b):
        def f(mod,a,o):
            X[b]=a[0].detach()
            Z[b]=torch.zeros_like(o,requires_grad=True)
            return o+Z[b]
        return f
    F=[]; record=[]
    with torch.enable_grad(),M.hooked([(L.dp(b),tap(b)) for b in range(L.nb)]):
        h=bank.run(0,0); m,top=bank.lead(h,0,2); P=bank.pos[0]
        for i in range(len(m)):
            k=int(P['k'][i]); owner=bank.B[0][k]; pos=int(P['t'][i])
            for r in range(2):
                lead=float(m[i,r].detach())
                record.append(dict(owner=owner,pos=pos,lead=lead,rival=int(top[i,r]),right=int(P['y'][i])))
                if lead>=(.8 if r==0 else .4) and not save: continue
                grads=torch.autograd.grad(m[i,r],[Z[b] for b in range(L.nb)],retain_graph=True)
                F.append((owner,pos,r,lead,[g[k].detach() for g in grads],[X[b][k] for b in range(L.nb)]))
    if save:
        torch.save(dict(records=record,rows=F),save)
    return Q,F,record

def prepare(L,F,b,surplus=.24,depth=192,exposure=None):
    """Every active token supplies coordinates. No 8-weight floor.
    The upper bound on each coordinate's reach uses the continuous cap.
    Support lower bounds here are for the individual tangent rows only."""
    need=np.array([surplus-f[3] for f in F])
    ix=[]; lower=0
    for j,(_,_,_,m,g,x) in enumerate(F):
        if need[j]<=0:continue
        a=(g[b].T@x[b]).abs_()
        v,i=a.flatten().topk(depth)
        if m<0:
            s=v.double().cumsum(0)*CAP
            lower=max(lower,1+int((s < -m-1.e-5).sum()))
        ix.append(i)
        if exposure is not None:
            ix.append((a/exposure[b]).flatten().topk(depth).indices)
    if not ix:return None
    ix=torch.cat(ix).unique()
    row,col=ix//L.d_in,ix%L.d_in
    A=torch.stack([(g[b][:,row]*x[b][:,col]).sum(0) for *_,g,x in F]).double().numpy()
    W=L.dp(b).weight.detach().flatten()[ix].double().numpy()
    lo,hi=limits(W,CAP)
    cost=np.ones(len(ix))
    if exposure is not None:
        r=exposure[b][col].numpy()
        cost+=(np.clip(r/np.median(r),.05,50)**.6)*.15
    return dict(ix=ix,A=A,w=W,lo=lo,hi=hi,need=need,cost=cost,lower=lower,b=b)

def fit(p,extra=0.,price=None):
    """Smallest feasible single coordinate, then signed L1 relaxation with exact grid refit."""
    A,w,lo,hi,c=(p[k] for k in ('A','w','lo','hi','cost'))
    need=p['need']+extra
    if need.max()<=0:return
    if price is not None:c=price
    # Intersect all scalar intervals at once. A*delta >= need.
    L=lo.copy();H=hi.copy()
    for a,v in zip(A,need):
        u=np.divide(v,a,out=np.zeros_like(a),where=a!=0)
        L=np.where(a>0,np.maximum(L,u),L)
        H=np.where(a<0,np.minimum(H,u),H)
        if v>0:H[a==0]=-np.inf
    from floors.sparse import bf
    z=bf(w+L,np.ceil)-w; y=bf(w+H.clip(-1,1),np.floor)-w
    d=np.where(L>0,z,y)
    ok=(L<=H)&(d>=L)&(d<=H)&(abs(d)<=CAP)&(A*d>=need[:,None]-1e-8).all(axis=0)
    if ok.any():
        j=np.argmin(np.where(ok,c*abs(d),np.inf))
        return p['ix'][j:j+1],torch.tensor(d[j:j+1],dtype=torch.float32)
    if len(A)==1:
        # Fractional knapsack, with legal sign-specific BF16 endpoints.
        m=np.where(A[0]>0,hi,lo); gain=m*A[0]
        seq=np.argsort(-gain/c)
        cum=gain[seq].cumsum(); k=int(np.searchsorted(cum,need[0]))
        if k>=len(seq):return
        d=np.zeros_like(w); d[seq[:k+1]]=m[seq[:k+1]]
        j=seq[k]; d[j]-=(cum[k]-need[0])/A[0,j]
    else:
        Mx=np.hstack((A*hi,A*lo))
        res=linprog(np.tile(c,2),-Mx,-need,bounds=(0.,1.),method='highs-ds')
        if not res.success:return
        d=res.x[:len(c)]*hi+res.x[len(c):]*lo
    d,_,gap,_=on_grid(A,need,w,lo,hi,d)
    if gap>1.e-4 or abs(d).max()>CAP:return
    ix=np.flatnonzero(d)
    if len(ix):return p['ix'][ix],torch.tensor(d[ix],dtype=torch.float32)

@torch.no_grad()
def evaluate(Q,E):
    """Batch the real suffix passes, a separate hypothetical block per copy."""
    low={}
    if not E:return low
    L=Q.L; P=Q.one.pos[0]
    for a in range(0,len(E),8):
        bs=list(E)[a:a+8]; outputs=Q._run(0,{b:E[b] for b in bs})
        # One head multiplication per group, only answer and stop positions.
        y=P['y']; h=torch.cat([outputs[b][P['k'],P['p']] for b in bs])
        width=len(y); scores=[]
        for h0 in h.split(48):
            lg=L.logits_of(h0); idx=torch.arange(len(lg)); yy=y.repeat(len(bs))[len(scores):len(scores)+len(lg)]
            v=lg[idx,yy]; lg[idx,yy]=-torch.inf
            scores.extend((v-lg.amax(1)).tolist())
        for j,b in enumerate(bs):low[b]=min(scores[j*width:(j+1)*width])
    return low

def test_it(L,it):
    r=L.reply(it['q'])
    return grade(r,it['forms'],it['rivals'])['hit'],r['text']

@contextlib.contextmanager
def trial(L,b,p):
    ix,d=p; w=L.dp(b).weight.data.flatten(); old=w[ix].clone()
    new=L.round_w(old+d)
    assert torch.equal(new-old,d) and (d.abs()<=CAP).all() and len(ix)==ix.unique().numel()
    w[ix]=new
    try: yield
    finally:w[ix]=old

def commit(L,b,p):
    ix,d=p; w=L.dp(b).weight.data.flatten()
    new=L.round_w(w[ix]+d)
    assert torch.equal(new-w[ix],d) and (d.abs()<=CAP).all()
    w[ix]=new

def option(b,p,lead,cost,roundname):
    i,d=p
    return dict(block=b,k=len(i),index=i.tolist(),delta=d.tolist(),l2=float(d.norm()),
                risk=cost,lead=lead,stage=roundname)
def restore(e):
    return e['block'],(torch.tensor(e['index']),torch.tensor(e['delta']))
def order(e):
    return (e['k'],e['risk'],e['l2'],-e['lead'])
def review_plan(e,others):
    """A triggered proposal cannot be erased. Its footprint becomes an explicit limit."""
    k=e['k']
    return dict(trigger=e['block'],moved=e['out'],budget=k-1,
                same_spot=k>1,other_spots=[b for b in others if b!=e['block']],
                reason='moved answer',if_no_smaller='joint retouch or unresolved')

class Arm:
    def __init__(self,L,old):
        self.L=L;self.old=old[:];self.events=[];self.bank=None
        self.pending=set()
    def keep(self,rows):
        self.old.extend(rows);self.bank=None
    def bank_now(self):
        if self.bank is not None or not self.old:return
        L=self.L
        rows=[M.row_of(L,r,r['tokens']) for r in self.old]
        tally=[torch.zeros(L.d_in) for _ in range(L.nb)]
        def f(b):
            def cap(module,args):
                x=args[0].detach();tally[b].add_((x*x).sum((0,1)))
            return cap
        hooks=[L.dp(b).register_forward_pre_hook(f(b)) for b in range(L.nb)]
        try:self.bank=M.Bank(L,plain(L).fast,rows,[0,*range(3,L.nb,4)],bs=12,exact=True)
        finally:
            for h in hooks:h.remove()
        self.price=[(v+.02*v.mean()+1e-12).sqrt() for v in tally]
    def probe(self,e,it,protected=()):
        b,p=restore(e)
        with trial(self.L,b,p):
            hit,e['says']=test_it(self.L,it);e['ok']=hit
            if not hit:return False
            if any(not test_it(self.L,r)[0] for r in protected):
                e['ok']=False;e['reason']='lost joint constraint';return False
            e['out']=[]
            if self.bank:
                room=self.bank.leads(b,exact=True)
                for i,r in enumerate(room):
                    if r<.03 and not test_it(self.L,self.old[i])[0]:e['out'].append(i)
        return True
    def search(self,it,rows,protect=(),returning=()):
        start=time.perf_counter(); L=self.L; log=dict(action='search',targets=len(rows),returning=list(returning),trials=[],reviews=[])
        self.events.append(log)
        self.bank_now()
        Q,F,raw=trace(L,rows)
        log['leads']=raw;log['trace_seconds']=time.perf_counter()-start
        if not F:return
        exposure=getattr(self,'price',None)
        pools={b:prepare(L,F,b,exposure=exposure) for b in range(L.nb)}
        pools={b:p for b,p in pools.items() if p}
        log['tangent_floors']={b:p['lower'] for b,p in pools.items()}
        log['map_seconds']=time.perf_counter()-start-log['trace_seconds']
        def scan(name,extra=0.,limit=None,flat=False,custom=None):
            t=time.perf_counter(); E={}
            if custom is None:
                for b,p in pools.items():
                    z=fit(p,extra=extra,price=np.ones_like(p['cost']) if flat else None)
                    if z and (not limit or len(z[0])<=limit):E[b]=z
            else:E=custom
            t1=time.perf_counter()
            low=evaluate(Q,E)
            winners=[]
            for b,p in E.items():
                i,d=p
                price=float(torch.linalg.vector_norm(d*exposure[b][i%L.d_in])) if exposure else float(d.norm())
                e=option(b,p,low[b],price,name)
                log['trials'].append(e)
                if low[b]>.001:winners.append(e)
            log.setdefault('phases',[]).append(dict(name=name,solve=t1-t,suffix=time.perf_counter()-t1,blocks=len(E)))
            return sorted(winners,key=order)
        def end(e):
            log.update(selected=e,seconds=time.perf_counter()-start)
            return e
        def can_commit(e):
            return not (set(e['out'])-set(returning)) and not (set(e['out'])&set(returning))
        def review(e):
            plan=review_plan(e,pools);log['reviews'].append(plan)
            if plan['budget']<1:return []
            # A new fit at a lower surplus, then an alternative at uniform prices.
            # Try stripping the least useful coefficient even if the current LP
            # cannot reach the boundary with fewer, since curvature can help.
            b,(ix,d)=restore(e)
            keep=d.abs().argsort(descending=True)[:plan['budget']]
            smaller=scan('review-cut',custom={b:(ix[keep],d[keep])})
            smaller+=scan('review-reprice',-.21,plan['budget'],flat=True)
            plan['shortlist']=[(s['block'],s['k']) for s in smaller]
            return sorted(smaller,key=order)
        candidates=scan('all')
        if not candidates:candidates=scan('extra-room',.65)
        if not candidates:
            # Relinearize at the most promising actual near misses, preserving
            # the old support as an available option, not a mandatory budget.
            near=sorted(log['trials'],key=lambda e:e['lead'],reverse=True)
            selected={}
            for e in near:
                if len(selected)>=3:break
                selected.setdefault(e['block'],restore(e)[1])
            for step in range(2):
                if not selected:break
                # AB.again reads gradients with trials in place, not committed.
                G=Q.again(selected,2);E={}
                for b,(ix,d) in selected.items():
                    if not G[b]:continue
                    x0=L.dp(b).weight.detach().flatten()
                    def lifted(g,x,m):
                        return m-float(((g[:,ix//L.d_in]*x[:,ix%L.d_in]).sum(0)*d).sum())
                    R=[(0,0,0,lifted(g,x,m),{b:g},{b:x}) for g,x,m,_ in G[b]]
                    a=prepare(L,R,b,surplus=.45,depth=384,exposure=exposure)
                    if a:
                        z=fit(a)
                        if z:E[b]=z
                candidates=scan('relinearize',custom=E)
                if candidates:break
                selected=E
        accepted=[];reviewed=False
        for e in candidates[:5]:
            if not self.probe(e,it,protect):continue
            accepted.append(e)
            if can_commit(e):return end(e)
            if not reviewed:
                reviewed=True
                for r in review(e)[:4]:
                    if self.probe(r,it,protect):
                        accepted.append(r)
                        if can_commit(r):return end(r)
        if accepted:
            # The clean alternatives did not pan out. Keep the new answer
            # and queue immediate retouches instead of reverting a commitment.
            e=min(accepted,key=lambda z:(len(z['out']),*order(z)))
            return end(e)
        log.update(selected=None,seconds=time.perf_counter()-start)
    def teach(self,it,mark):
        L=self.L
        if test_it(L,it)[0]:return
        row,ranks=choose(L,it)
        self.events.append(dict(action='choose',target=L.tok.decode(row['tg'][:-1]),scores=ranks))
        e=self.search(it,[row])
        if not e:return
        commit(L,*restore(e)); self.bank=None
        m=mark("answer_in")
        self.pending.update(m['out'])
        for k in range(12):
            if m['stop']:break
            self.pending={i for i in self.pending if not test_it(L,self.old[i])[0]}
            if not self.pending and m['new_right']:break
            ids=sorted(self.pending)[:3]
            targets=[M.row_of(L,self.old[i],self.old[i]['tokens']) for i in ids]
            # Keep the corrected target jointly with up to three measured losses.
            e=self.search(it,[row,*targets],protect=[self.old[i] for i in ids],returning=ids)
            if not e and len(ids)>1:e=self.search(it,[row,targets[0]],protect=[self.old[ids[0]]],returning=ids[:1])
            if not e:
                self.events.append(dict(action='unresolved',pending=sorted(self.pending)))
                break
            commit(L,*restore(e));self.bank=None
            m=mark("round");self.pending.update(m['out'])
