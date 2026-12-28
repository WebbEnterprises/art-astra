"""Measure sensitivity to partial removal of one of two learned weights.

From the project directory run
    python -B forecast_lesson.py MODEL_DIR runs/forecast-lesson.json

This retrospective stress test uses public practice replies only. It estimates
local stability near two known edits. Never apply these reversals in a lesson.
"""
from pathlib import Path
import argparse
import time
import forecast_probe as probe
from forecast_probe import M,R,split,bench,reproduce,pilot,torch


def test_points(L,p):
    b,ix=p['b'],p['index']
    w=float(L.dp(b).weight.detach().flatten()[ix])
    assert w==p['value']
    for fraction in (.25,.5,.75,1.):
        new=float(L.round_w(torch.tensor(w-fraction*p['delta'])))
        assert new!=w and (fraction<1 or new==p['before'])
        yield fraction,split.make_entry(L,b,ix,w,new-w)


def main(model,out):
    lock=reproduce.load('model-lock.json')
    reproduce.verify_dir(model,lock['sha256'])
    ref=reproduce.load('results/lesson.json')
    edits=[g['patch'][0] for g in ref['groups']]
    assert len(edits)==2 and all(len(g['patch'])==1 for g in ref['groups'])
    controls=[r for r in ref['final'] if r['term']=='Duodenum']
    assert len(controls)==5
    L=bench.load(model)
    pilot.spill(L)
    stock=probe.read(L,controls)
    with split.preview(L,edits):
        answers=probe.read(L,controls)
        assert all(a['tokens']==g['tokens'] and a['right'] and a['stop']
                   for g,a in zip(controls,answers,strict=True))
        rows=[M.row_of(L,g,g['tokens']) for g in controls]
        started=time.monotonic()
        trials=[dict(patch=p,fraction=f,selected_for=[],predicted_leads=[])
                for e in edits for f,p in test_points(L,e)]
        baseline=[]
        for j in range(0,len(rows),4):
            raw,factors,_=R._trace_batch(L,rows[j:j+4])
            for row,traces in zip(raw,factors,strict=True):
                lead={(t['pos'],k%2):t['lead'] for k,t in enumerate(row)}
                baseline.append(min(lead.values()))
                for trial in trials:
                    trial['predicted_leads'].append(probe.predict(lead,traces,trial['patch']))
        assert min(baseline)>0
        for trial in trials:
            trial['predicted_changes']=[i for i,m in enumerate(trial['predicted_leads']) if m<=0]
        record=dict(model=lock['repo'],revision=lock['revision'],threads=torch.get_num_threads(),
                    torch_version=str(torch.__version__),parent_edits=edits,controls=controls,
                    baseline=baseline,trials=trials,complete=False,
                    note='Retrospective public lesson. Exact prior path against close rivals, with alternate '
                         'wordings graded separately. Single-weight partial reversals of known edits. The grade '
                         'uses the local lesson key. These are five related questions, with repeated checks.',
                    planning_seconds=time.monotonic()-started)
        bench.save(out,record)
        print('Forecasts saved',baseline,flush=True)
        for t in trials:
            p=t['patch']
            with split.preview(L,[p]):
                a=probe.read(L,controls)
            assert float(L.dp(p['b']).weight.detach().flatten()[p['index']])==p['before']
            changed=[i for i,(v,w) in enumerate(zip(a,answers,strict=True))
                     if (v['tokens'],v['stop'])!=(w['tokens'],w['stop'])]
            t.update(changed=changed,lost=[i for i,v in enumerate(a) if not v['right']],
                     new_replies={str(i):a[i] for i in changed},restored=True)
            print(p['row'],t['fraction'],t['predicted_changes'],changed,t['lost'],flush=True)
            bench.save(out,record)
        assert probe.read(L,controls)==answers
    assert probe.read(L,controls)==stock
    record.update(complete=True,parents_replayed=True,elapsed_seconds=time.monotonic()-started,
                  counts=probe.confusion(trials))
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
