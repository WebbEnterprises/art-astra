"""Training-only joint search for a cheap first foothold. Reports all screened wordings."""
import run,bench,pilot,sys,torch,numpy as np,time,contextlib,json
from arms import precision as P
from floors import pairs
from art_server.duet_trainer_v11 import method as M

def data(L):
    bank=[]
    for concept in ('fibula','gallbladder','duodenum','ileum'):
        c=next(c for c in bench.ideas() if c['ch']=='01' and c['id']==concept)
        for q in bench.flat(c['teach'])[:10]:
            it=bench.item(c,q)
            bank.append(M.row_of(L,it,L.target_ids('A',it['term'])))
    return bank

def read(L,rows):
    m=M.Bank(L,P.plain(L).fast,rows,[0],bs=10,exact=True)
    return m.first

def rank(L,F,b):
    # Keep physical leverage, not just a gradient normalized by average RMS.
    G=[(g[b],x[b],.045-m) for _,_,_,m,g,x in F]
    top=[];floor=0
    for g,x,c in G:
        if c<=0:continue
        a=(g.T@x).abs_()
        v,j=a.flatten().topk(24)
        if c>float(v[:2].sum())*.08+1e-5:return None
        top.append(j)
    if not top:return None
    ix=torch.stack(top,1).flatten().tolist()
    return G,np.array(list(dict.fromkeys(ix))[:32])

def rounded(L,b,idx,d):
    w=L.dp(b).weight.detach().flatten()[idx]
    x=L.round_w(w+d)-w
    for _ in range(6):
        if not (x.abs()>.08).any():break
        d=torch.where(x.abs()>.08,d*.995,d); x=L.round_w(w+d)-w
    return idx,x

def controls(L,row,b,p,other,seed=711):
    ix,d=p; rng=torch.Generator().manual_seed(seed);w=L.dp(b).weight.detach().flatten()
    ans=[]
    def go(kind,patch):
        j,z=patch
        with P.trial(L,b,patch):
            ok,text=P.test_it(L,row)
        ans.append(dict(kind=kind,idx=j.tolist(),delta=z.tolist(),norm=float(z.norm()),right=ok,text=text))
    go('reverse',rounded(L,b,ix,-d))
    for _ in range(100):
        j=torch.randperm(256,generator=rng)[:len(ix)]+int(torch.randint(len(w)-256,(1,),generator=rng))
        q=rounded(L,b,j,torch.where(torch.rand(len(ix),generator=rng)>.5,d,-d))
        if abs(float(q[1].norm()/d.norm())-1)<.01:break
    go('random',q)
    wrong=dict(row,term=other['term'],forms=other['forms'],rivals=other['rivals'])
    wrong=M.row_of(L,wrong,L.target_ids('A',wrong['term']))
    _,F,_=P.trace(L,[wrong])
    if F:
        a=sum((max(.01,.3-m)*(g[b].T@x[b])) for _,_,_,m,g,x in F).flatten()
        j=a.abs().topk(len(ix)).indices
        go('wrong '+other['term'],rounded(L,b,j,a[j].sign()*d.abs()))
    return ans

def main(model,out):
    L=bench.load(model);pilot.spill(L);old,watch=pilot.prep(L)
    t0=time.perf_counter()
    rows=data(L);leads=read(L,rows)
    doc=dict(old=old,watch=watch,pool=[dict(q=r['q'],answer=r['term'],lead=m) for r,m in zip(rows,leads)],attempts=[])
    bench.save(out,doc)
    print('screened',len(rows),'negative',sum(m<0 for m in leads),flush=True)
    count=0
    for j in sorted([j for j,m in enumerate(leads) if m<0],key=lambda j:-leads[j]):
        row=rows[j];ok,text=P.test_it(L,row)
        trial=dict(index=j,before=text,stock_ok=ok);doc['attempts'].append(trial);bench.save(out,doc)
        if ok:continue
        count+=1; print('attempt',j,row['q'],text,leads[j],flush=True)
        Q,F,raw=P.trace(L,[row]);trial.update(leads=raw,stages=[])
        pools={b:rank(L,F,b) for b in range(L.nb)}
        for k in (1,2):
            E={};stage={'budget':k,'eligible':[],'tries':[]};trial['stages'].append(stage)
            for b,ps in pools.items():
                if not ps:continue
                facts,short=ps
                res=pairs.solve(L.dp(b).weight.detach(),facts,short,max_k=k)
                stage['eligible'].append([b,int(res['checked_one']),int(res['checked_two'])])
                if not res['ok']:continue
                ix=torch.tensor(res['index'],dtype=torch.long)
                val=torch.tensor(res['value'],dtype=torch.float32)
                d=val-L.dp(b).weight.detach().flatten()[ix]
                if len(ix)!=k:continue
                E[b]=(ix,d)
            # A minimal step can fall short on a nonlinear path. Probe the
            # cap on that support as a separate, uncommitted response test.
            for name,proposals in [('edge',E),('cap',{b:rounded(L,b,ix,.08*d.sign()) for b,(ix,d) in E.items()})]:
                low=P.evaluate(Q,proposals)
                stage[name]=low;bench.save(out,doc)
                for b in sorted([b for b in proposals if low[b]>0],key=lambda b:float(proposals[b][1].norm())):
                    p=proposals[b]; ix,d=p;w=L.dp(b).weight.detach().flatten();before=w[ix].clone()
                    with P.trial(L,b,p):
                        hit,reply=P.test_it(L,row)
                        bad=bench.still(L,old) if hit else None
                        wd=bench.still(L,watch) if hit else None
                        after=read(L,rows) if hit and not bad else None
                    rec=dict(method=name,b=b,idx=ix.tolist(),r=(ix//L.d_in).tolist(),c=(ix%L.d_in).tolist(),before=before.tolist(),
                             value=(before+d).tolist(),delta=d.tolist(),right=hit,says=reply,old_out=bad,watch_out=wd,margin=low[b])
                    stage['tries'].append(rec);bench.save(out,doc)
                    if not hit or bad:continue
                    other=next(r for r in rows if r['term']!=row['term'])
                    rec['controls']=controls(L,row,b,p,other)
                    rec['after_train_leads']=after
                    doc.setdefault('witnesses',[]).append(dict(prompt=j,patch=rec));doc['seconds']=time.perf_counter()-t0
                    bench.save(out,doc)
                    print('found',j,b,k,rec['r'],rec['c'],reply,flush=True)
                    if k==1:return
                    break
                if doc.get('witnesses') and doc['witnesses'][-1]['prompt']==j:break
        if count==6:break
    doc['seconds']=time.perf_counter()-t0;bench.save(out,doc)
if __name__=='__main__':main(*sys.argv[1:])
