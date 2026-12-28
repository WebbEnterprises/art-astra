"""Recover the original singleton from stock and verify it. Run in the extracted directory."""
from pathlib import Path
import sys, hashlib, json, argparse, time


def load(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def verify_dir(root, mapping):
    for name, expected in mapping.items():
        p=Path(root)/name
        if not p.is_file() or sha(p)!=expected:
            raise SystemExit(f'Missing or mismatched file {p}. Use the exact pinned snapshot or a fresh extraction.')
    print('Verified',len(mapping),'files in',root,flush=True)


def match(record, reference):
    """Runs only after proposals have been computed and saved."""
    p=reference['patch']
    return [e for e in record['candidates'] if all(v==p[k] for k,v in e['patch'].items())]


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('model',nargs='?',type=Path,help='local stock Qwen model folder')
    a.add_argument('--fetch',action='store_true',help='download pinned model files to the given new folder')
    a.add_argument('--out',type=Path,default=Path('rerun/recovery.json'))
    a.add_argument('--check',action='store_true',help='check packaged files and saved evidence only')
    args=a.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O to keep all checks enabled.')
    if args.check:
        manifest={n:h for h,n in (line.split('  ',1) for line in Path('SHA256SUMS').read_text().splitlines())}
        verify_dir('.',manifest)
        old=load('results/verify19.json')
        for name in ['direct','first_try','recovery']:
            r=load('results/'+name+'.json')
            hits=match(r,old)
            assert len(hits)==1 and r['restored']==r['stock']
            print(name,'found',hits[0]['patch'])
        assert r['trial']['passed'] and not r['monitor_out'] and not r['extra_out']
        print('Recorded verification passed. No new inference requested.')
        return
    if args.model is None:
        a.error('give a model directory, or use --check')
    if args.out.exists() or args.out.suffix.lower()!='.json':
        a.error('choose an unused JSON path with --out')
    lock=load('model-lock.json')
    if args.fetch:
        if args.model.exists() and any(args.model.iterdir()):
            a.error('use an empty target for --fetch, or omit --fetch for local weights')
        from huggingface_hub import snapshot_download
        snapshot_download(lock['repo'],revision=lock['revision'],local_dir=str(args.model),
                          allow_patterns=list(lock['sha256']))
    verify_dir(args.model,lock['sha256'])
    import run, bench, pilot, joint, direct_search as D
    from arms import split as S
    L=bench.load(str(args.model))
    pilot.spill(L)
    data=joint.data(L)
    items=[data[22], data[20]]
    rec=dict(questions=[q['q'] for q in items],model=lock['repo'], revision=lock['revision'],
             model_sha256=lock['sha256']['model.safetensors-00001-of-00001.safetensors'],
             stock=D.read(L,items))
    start=time.perf_counter()
    D.propose(L,items,rec)
    rec['search_seconds']=time.perf_counter()-start
    rec['discovery_digest']=hashlib.sha256(json.dumps(rec['candidates'],sort_keys=True).encode()).hexdigest()
    bench.save(str(args.out),rec)
    print('Fresh search complete.',rec['total_sites'],'sites,',rec['joint_sites'],'predicted sites,',
          len(rec['candidates']),'value proposals. Now opening the reference.',flush=True)
    # Deliberately keep reference I/O after discovery. No sequential edits are applied.
    reference=load('results/verify19.json')
    hits=match(rec,reference)
    if len(hits)!=1 or reference['q']!=items[0]['q']:
        raise SystemExit('Reference not recovered exactly. Fresh proposals are saved for review.')
    e=hits[0]
    rec['reference_match']=e
    print('Exact reference recovered',e['patch'],flush=True)
    old,watch=pilot.prep(L)
    rec.update(protected=len(old),monitor=len(watch),trial=D.check(L,items,e,old))
    bench.save(str(args.out),rec)
    extra=[]
    for offset in (12,22,32):
        rows,_=pilot.prep(L,n=10,w=0,offset=offset)
        extra.extend(rows)
    rec['extra']=len(extra)
    rec['checks']={k:[x['q'] for x in v] for k,v in [('protected',old),('monitor',watch),('extra',extra)]}
    with S.preview(L,[e['patch']]):
        rec.update(monitor_out=bench.still(L,watch),extra_out=bench.still(L,extra))
    rec['restored']=D.read(L,items)
    rec['ok']=bool(rec['trial']['passed'] and rec['stock']==rec['restored'] and
                   not any(x['exact'] for x in rec['stock']) and
                   not rec['monitor_out'] and not rec['extra_out'] and
                   (len(old),len(watch),len(extra))==(8,3,26))
    bench.save(str(args.out),rec)
    print('Answers',rec['trial']['answers'],'\nRecovery passed',rec['ok'],'\nLog',args.out)
    if not rec['ok']:
        raise SystemExit(1)

if __name__=='__main__':
    main()
