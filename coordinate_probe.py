"""Post-hoc matched-parent controls. These are measurements of previews only.

Neither accepted training edits nor extra directory entries are generated.
"""
from pathlib import Path
import argparse
import run, bench, pilot, reproduce, torch
from arms import split
from phrasing_probe import items, session, stamp
from coverage_probe import replies


def setup():
    f,d=reproduce.load('examples/phrasing.json')
    controls=reproduce.load('examples/lesson.json')['protect']
    ft,held,_,fc=items(f,controls)
    dt,_,_,_=items(d,controls)
    # Decide on a fixed mixed-topic panel before replaying any of the four moves.
    panel=[ft[1],fc[0],dt[2],dt[0],held[3],ft[4]]
    comparison=reproduce.load('results/phrasing-probe.json')['cases']
    fib,duo=({arm['mode']:arm for arm in c['runs']}['one'] for c in comparison)
    follow=reproduce.load('results/coverage-probe.json')['cases'][0]
    neg510=follow['steps'][0]['tests'][0]['patch']
    neg548=fib['net'][0]
    pos510=duo['net'][2]
    pos548=duo['trace'][-1]['tests'][1]['patch'][0]
    probes=[neg510,pos510,neg548,pos548]
    if [(p['b'],p['row'],p['col'],p['delta']>0) for p in probes]!=[
            (12,510,1163,False),(12,510,1163,True),(12,548,1163,False),(12,548,1163,True)]:
        raise ValueError('Selected observations changed. Review site identities before testing.')
    return panel,probes


def main(model,out):
    if not __debug__:
        raise ValueError('Run without -O')
    panel,moves=setup()
    lock=reproduce.load('model-lock.json')
    reproduce.verify_dir(model,lock['sha256'])
    L=bench.load(model)
    pilot.spill(L)
    if L.store_dtype!=torch.bfloat16:
        raise ValueError('Need BF16 parent')
    clean=stamp(L)
    doc=dict(model=lock['repo'],revision=lock['revision'],threads=torch.get_num_threads(),
             tensor=L.file_key(12)[1],torch=str(torch.__version__),checkpoint=lock['sha256']['model.safetensors-00001-of-00001.safetensors'],
             tokenizer=lock['sha256']['tokenizer.json'],accepted=False,diagnostic_only=True,
             note='Post-hoc single-cell previews on stock. The duodenum moves originally came from a different resident state. Directions have different magnitudes.',
             questions=[r['q'] for r in panel],trials=[])
    for p in [None,*moves,None]:
        with split.preview(L,[p] if p else []):
            if p and float(L.dp(p['b']).weight.detach().flatten()[p['index']])!=p['value']:
                raise RuntimeError('Endpoint mismatch')
            rows=session(L).read(panel,'diagnostic only')
        if stamp(L)!=clean:
            raise RuntimeError('Failed to restore stock')
        trial=dict(patch=p,replies=replies(rows),restored=True)
        doc['trials'].append(trial)
        print((p['row'],p['delta']) if p else 'stock',[r['text'][:50] for r in rows],flush=True)
    if doc['trials'][0]!=doc['trials'][-1]:
        raise RuntimeError('Control failed')
    bench.save(out,doc)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    if args.out.exists() or args.out.is_symlink() or args.out.suffix!='.json' or args.out.resolve().is_relative_to(args.model.resolve()):
        p.error('Choose a new JSON file outside the model')
    main(args.model,args.out)
