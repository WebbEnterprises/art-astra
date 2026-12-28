"""Repeat an identical target trace with different path batch widths on the pinned CPU parent."""
import run, bench, pilot, reproduce
import argparse, json, time, platform
from pathlib import Path
import numpy as np
import torch
from arms import dot_resolver as R

def run_trace(L,items,width):
    doc={'resolver':{}}
    t=time.perf_counter()
    groups,routes,facts=R._trace(L,items,doc,path_batch=width)
    elapsed=time.perf_counter()-t
    # Check directional derivatives on a fixed, evenly spaced sample of cells in every block.
    r=torch.arange(32)*L.d_out//32
    c=torch.arange(32)*L.d_in//32
    values=np.stack([np.stack([(g[b][:,r].double()*x[b][:,c].double()).sum(0).numpy()
                    for b in range(L.nb)]) for *_,g,x in facts])
    rec=dict(width=width,paths=len(routes),active=len(facts),seconds=elapsed,**doc['resolver'])
    keys=[(p['prompt'],tuple(p['ids']),tuple((v['pos'],v['rival'],v['right']) for v in p['traces']),p['active'])
          for p in doc['paths']]
    keys.append(tuple((owner,pos,rival_order) for owner,pos,rival_order,*_ in facts))
    return rec,keys,np.array([f[3] for f in facts]),values

def main(model,out):
    lock=reproduce.load('model-lock.json')
    reproduce.verify_dir(model,lock['sha256'])
    L=bench.load(model)
    pilot.spill(L)
    doc=dict(model=lock['repo'],revision=lock['revision'],threads=torch.get_num_threads(),
        fixture=reproduce.sha('examples/phrasing.json'),torch=str(torch.__version__),
        python=platform.python_version(),cases=[])
    cases=reproduce.load('examples/phrasing.json')
    # Warm up autograd outside the measured trials.
    R._trace(L,[dict(term=cases[0]['term'],q=cases[0]['fit'][0])],{'resolver':{}})
    for k,case in enumerate(cases):
        items=[dict(term=case['term'],q=q) for q in case['fit']]
        trials=[]
        ref=None
        for widths in ((4,10),(10,4)):
            for width in (widths if not k else reversed(widths)):
                row,keys,m,v=run_trace(L,items,width)
                if ref is None:ref=keys,m,v
                same=keys==ref[0]
                row.update(same_active_and_rivals=same)
                if same:
                    row.update(max_margin_difference=float(abs(m-ref[1]).max()),
                               sampled_slopes=int(v.size),max_slope_difference=float(abs(v-ref[2]).max()))
                print(case['term'],row,flush=True)
                trials.append(row)
        doc['cases'].append(dict(term=case['term'],trials=trials))
        bench.save(out,doc)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    if args.out.exists() or args.out.is_symlink() or args.out.suffix!='.json' or args.out.resolve().is_relative_to(args.model.resolve()):
        p.error('Choose an unused JSON file outside the model')
    main(args.model,args.out)
