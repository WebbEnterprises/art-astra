"""Paired advisory replay against uncached, solo decoding on unchanged model copies.

Run from the extracted project folder:
    python verify_replay.py MODEL_DIR rerun/retention-check.json
The two canaries deliberately preserve former model outputs, not factual labels.
No result here certifies edits for other questions.
"""
import run, bench, pilot, torch, json, sys, time
from pathlib import Path
from arms import split
from retention import Replay

def inputs(fix):
    ordinary=[dict(q=x['q'],term=x['a'][0],forms=x['a'],rivals=[],cid=f'everyday/{i}')
              for i,x in enumerate(fix['ordinary'])]
    canaries=[dict(q=x['q'],term=x['stock_text'].strip(),forms=[x['stock_text'].strip()],
                    rivals=[],cid=f'former-output/{i}') for i,x in enumerate(fix['canaries'])]
    return ordinary+canaries,len(ordinary)

def evaluate(model,out):
    fix=json.loads(Path('examples/retention-preview.json').read_text())
    suite,n=inputs(fix)
    L=bench.load(model)
    pilot.spill(L)
    start=time.perf_counter()
    held=bench.ask(L,suite,alone=True)
    base_seconds=time.perf_counter()-start
    if not all(r['right'] for r in held) or [r['text'] for r in held[n:]] != [r['stock_text'] for r in fix['canaries']]:
        raise ValueError("unexpected parent replies, check model and prompt settings")
    start=time.perf_counter()
    guard=Replay(L,held,stride=4,margin=.02,max_mb=128)
    setup=time.perf_counter()-start
    doc=dict(ordinary=n,former_output_canaries=len(held)-n,threads=torch.get_num_threads(),
             note='Last two rows track changes in old generated replies. They do not assess factual accuracy.',
             cache_setup_seconds=setup,stock_decode_seconds=base_seconds,
             cache_bytes=guard.cache_bytes,checkpoints=list(guard.keep),
             held=[dict(q=r['q'],id=r['cid'],stock=r['text']) for r in held],trials=[])
    if not guard.cache_bytes:
        raise RuntimeError("cache disabled")
    print("setup",setup,"baseline",base_seconds,flush=True)
    for i,case in enumerate(fix['proposals']):
        patch=[]
        for p in case['patch']:
            before=float(L.dp(p['b']).weight.detach().flatten()[p['index']])
            if 'before' in p and p['before']!=before:
                raise ValueError('wrong preview parent')
            patch.append(dict(p,before=before))
        def fresh():
            t=time.perf_counter()
            v=bench.ask(L,held,alone=True)
            return v,time.perf_counter()-t
        with split.preview(L,patch):
            if i%2:
                actual,seconds=fresh()
            report=guard.check(min(p['b'] for p in patch))
            if not i%2:
                actual,seconds=fresh()
        for p in patch:
            if p['before']!=float(L.dp(p['b']).weight.detach().flatten()[p['index']]):
                raise AssertionError("parent failed to restore")
        out_idx=[j for j,r in enumerate(actual) if not r['right']]
        changed=[dict(index=j,before=h['text'],after=r['text']) for j,(h,r) in
                 enumerate(zip(held,actual,strict=True)) if r['text']!=h['text']]
        trial=dict(name=case['name'],writes=len(patch),cache_first=not i%2,replay=report,
                   solo_seconds=seconds,solo_out=out_idx,changed=changed,
                   agreement=out_idx==report['out'],restored=True)
        doc['trials'].append(trial)
        print(trial,flush=True)
        bench.save(out,doc)
    guard.invalidate()
    doc['seconds_replay']=sum(r['replay']['seconds'] for r in doc['trials'])
    doc['seconds_fresh']=sum(r['solo_seconds'] for r in doc['trials'])
    doc['seconds_replay_including_setup']=doc['seconds_replay']+setup
    doc['detected_ordinary_change']=any(j<n for r in doc['trials'] for j in r['replay']['out'])
    doc['detected_former_change']=any(j>=n for r in doc['trials'] for j in r['replay']['out'])
    doc['passed']=all(r['agreement'] for r in doc['trials']) and doc['detected_former_change'] and doc['detected_ordinary_change']
    bench.save(out,doc)
    if not doc['passed']:
        raise RuntimeError("inspect incomplete detection or replay disagreement")
if __name__=='__main__':
    evaluate(*sys.argv[1:])
