"""Forecast path changes on public controls, then test each edit in isolation.

From the project directory run
    python -B forecast_probe.py MODEL_DIR runs/forecast.json
This pressure test deliberately selects sensitive sites. Never install them.
"""
from pathlib import Path
import argparse
import time
import run
import bench
import pilot
import reproduce
import torch
import numpy as np
from arms import dot_resolver as R, split
from floors.sparse import limits
from art_server.duet_trainer_v11 import method as M

BLOCKS=(12,20,23)
CAP=.08

def read(L,items):
    from art_server.engine.learner import grade
    answers=L.reply_many([t['q'] for t in items],bmax=1,maxnew=64)
    return [dict(tokens=[int(v) for v in r['tokens'] if v not in L.stops],stop=bool(r['stop']),
                 text=r['text'],right=bool(grade(r,it['forms'],it['rivals'])['hit']))
            for it,r in zip(items,answers,strict=True)]

def predict(lead,parts,p):
    # Only close races are differentiated. All other margins stay constant.
    b,r,c=p['b'],p['row'],p['col']
    margins=dict(lead)
    for _,pos,j,m,g,x in parts:
        slope=float(torch.dot(g[b][:,r].double(),x[b][:,c].double()))
        margins[pos,j]=m+p['delta']*slope
    return min(margins.values())

def plan(L,rows):
    margins=[]; parts=[]
    for j in range(0,len(rows),4):
        raw,factors,_=R._trace_batch(L,rows[j:j+4])
        for row,traces in zip(raw,factors,strict=True):
            terms={(v['pos'],k%2):v['lead'] for k,v in enumerate(row)}
            margins.append(terms)
            parts.append(traces)
    baseline=[min(v.values()) for v in margins]
    if min(baseline)<=0: raise ValueError('Parent path is unstable under batched tracing')
    # The two weakest replies, selected before any changes. For each block
    # and reply use its largest absolute scalar derivative, with both signs.
    chosen=sorted(range(len(rows)),key=lambda i:baseline[i])[:2]
    trials=[]
    for i in chosen:
        _,_,_,m,g,x=min(parts[i],key=lambda p:p[3])
        if m!=baseline[i]:raise ValueError('Missing trace')
        for b in BLOCKS:
            slope=g[b].double().T @ x[b].double()
            ix=int(slope.abs().argmax())
            w=float(L.dp(b).weight.detach().flatten()[ix])
            for endpoint in limits(np.array([w]),CAP):
                step=endpoint[0]
                p=split.make_entry(L,b,ix,w,float(step))
                same=next((v for v in trials if v['patch']==p),None)
                if same is not None:
                    same['selected_for'].append(i)
                    continue
                forecast=[predict(a,t,p) for a,t in zip(margins,parts,strict=True)]
                trials.append(dict(patch=p,selected_for=[i],predicted_leads=forecast,
                                   predicted_changes=[k for k,v in enumerate(forecast) if v<=0]))
    return baseline,trials

def confusion(trials,subset='all'):
    c=dict(tp=0,fp=0,tn=0,fn=0)
    for t in trials:
        for i in range(len(t['predicted_leads'])):
            if subset=='other' and i in t['selected_for']:continue
            if subset=='selected' and i not in t['selected_for']:continue
            y=i in t['changed']
            f=i in t['predicted_changes']
            c[('t' if y==f else 'f')+('p' if f else 'n')]+=1
    return c

def main(model,out):
    lock=reproduce.load('model-lock.json')
    reproduce.verify_dir(model,lock['sha256'])
    L=bench.load(model)
    pilot.spill(L)
    guards,_=pilot.prep(L,n=8,w=0)
    if len(guards)!=8 or L.nb!=24 or L.store_dtype!=torch.bfloat16:raise ValueError('Unexpected parent')
    answers=read(L,guards)
    if not all(a['stop'] and a['right'] and a['tokens']==g['tokens'] for a,g in zip(answers,guards,strict=True)):
        raise ValueError('Parent failed a control')
    rows=[M.row_of(L,g,g['tokens']) for g in guards]
    start=time.monotonic()
    margins,trials=plan(L,rows)
    record=dict(model=lock['repo'],revision=lock['revision'],threads=torch.get_num_threads(),
        torch_version=str(torch.__version__),cap=CAP,blocks=BLOCKS,
        controls=[dict(q=g['q'],**a) for g,a in zip(guards,answers,strict=True)],
        baseline=margins,trials=trials,planning_seconds=time.monotonic()-start,complete=False,
        note='All predictions written before any edit. Stress-selected sites, two signs, repeated controls. '
             'Change means a different generated token path or stop decision. Loss uses a local key. '
             'Neither predicts generalization. Independent temporary changes, no training or history writes.')
    bench.save(out,record)
    print('Forecasts saved',record['planning_seconds'],len(trials),flush=True)
    for t in trials:
        p=t['patch']
        with split.preview(L,[p]):
            a=read(L,guards)
        assert float(L.dp(p['b']).weight.detach().flatten()[p['index']])==p['before']
        changed=[i for i,(v,w) in enumerate(zip(a,answers,strict=True))
                 if (v['tokens'],v['stop'])!=(w['tokens'],w['stop'])]
        t.update(changed=changed,lost=[i for i,v in enumerate(a) if not v['right']],
                 new_replies={str(i):a[i] for i in changed},restored=True)
        print(p['b'],p['row'],p['col'],t['predicted_changes'],changed,t['lost'],flush=True)
        bench.save(out,record)
    if answers!=read(L,guards):raise ValueError('Final parent replay differed')
    record.update(complete=True,parent_replayed=True,elapsed_seconds=time.monotonic()-start,
                  counts={s:confusion(trials,s) for s in ('all','selected','other')})
    bench.save(out,record)
    print(record['counts'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    if not __debug__ or args.out.exists() or args.out.suffix!='.json' or args.model.resolve() in args.out.resolve().parents:
        ap.error('Use a new JSON output outside the model folder with Python assertions enabled')
    main(args.model,args.out)
