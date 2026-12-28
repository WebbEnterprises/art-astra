"""Paired training diagnostic for the public Dot V2 core and ART Astra. No hosted jobs."""
import run, bench, pilot, joint, torch, time, sys, json
from art_server.dot_art_trainer_v2 import method as M
from direct_search import read


def report(L,items,old,watch,other):
    with torch.no_grad():
        # In addition to normalized exact matching, record the broader authorized grader.
        r=read(L,items)
        old_out=bench.still(L,old)
        watch_out=bench.still(L,watch)
        o=bench.ask(L,other,True)
    return dict(targets=r,protected_out=old_out,monitor_out=watch_out,
                other=[dict(q=x['q'],text=x['text'],accepted=x['right'],
                     exact=bool(x['right'] and x['text'].strip().casefold()==x['term'].casefold())) for x in o])


def main(model,mode,out):
    L=bench.load(model)
    pilot.spill(L)
    data=joint.data(L)
    items=[data[22],data[20]]
    other=[data[i] for i in range(20,30) if i not in (20,22)]
    old,watch=pilot.prep(L)
    t=time.perf_counter()
    D=M.Desk(L,old,[],log=lambda *a,**k:None)
    doc=dict(mode=mode,setup_seconds=time.perf_counter()-t,questions=[a['q'] for a in items],
             protected=len(old),monitor=len(watch),audit_other=[x['q'] for x in other])
    before=[L.dp(b).weight.detach().bfloat16().clone() for b in range(L.nb)]
    doc['stock']=report(L,items,old,watch,other)
    bench.save(out,doc)
    t=time.perf_counter()
    if mode=='dot':
        result=M.tiny_edit(D,items)
    elif mode=='astra':
        import astra
        result=astra.tiny_edit(D,items)
    else:
        raise ValueError('use dot or astra')
    doc.update(edit_seconds=time.perf_counter()-t,core_ok=bool(result.get('ok')),
               trace=getattr(D,'astra_events',[]))
    doc['patch']=[]
    for b,w in enumerate(before):
        cur=L.dp(b).weight.detach().flatten()
        ix=torch.where(cur!=w.flatten())[0]
        if len(ix):
            doc['patch'].append(dict(b=b,index=ix.tolist(),before=w.flatten()[ix].tolist(),
                                     value=cur[ix].tolist()))
    doc['changed']=sum(len(e['index']) for e in doc['patch'])
    print(mode,doc['edit_seconds'],doc['changed'],doc['core_ok'],flush=True)
    bench.save(out,doc)
    audit=time.perf_counter()
    doc['final']=report(L,items,old,watch,other)
    doc['audit_seconds']=time.perf_counter()-audit
    print(doc['final']['targets'],doc['final']['protected_out'],doc['final']['monitor_out'],
          sum(a['exact'] for a in doc['final']['other']),flush=True)
    bench.save(out,doc)

if __name__=='__main__':
    main(*sys.argv[1:])
