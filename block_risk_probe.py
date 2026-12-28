"""Paired public counterfactuals. Run python -B block_risk_probe.py MODEL_DIR runs/block-risk.json."""
import argparse
from pathlib import Path
import time
import run
import bench
import joint
import pilot
import reproduce
import torch
import numpy as np
from arms import dot_resolver as R, split, precision
from floors.sparse import limits
from art_server.duet_trainer_v11 import method as M

BLOCKS = (23, 20, 19)
CAP = .08
AIM = .045


def endpoint(L, trace, b, goal):
    """Rank both signed BF16 endpoints on the same screened sites for each block."""
    groups, paths, facts = trace
    idx = R._reachable(facts, paths, b, AIM, CAP)
    if not len(idx):
        return None
    rows, cols = idx // L.d_in, idx % L.d_in
    slopes = torch.stack([(g[b][:, rows].double()*x[b][:, cols].double()).sum(0)
                          for *_, g, x in facts]).numpy()
    m = np.array([f[3] for f in facts])
    w = L.dp(b).weight.detach().flatten()[idx].double().numpy()
    choices = []
    for step in limits(w, CAP):
        v = m[:,None] + slopes*step
        p = np.stack([v[k].min(axis=0) if k else np.full(len(idx),.4) for k in paths])
        leads = np.stack([p[k].max(axis=0) for k in groups])
        score = leads[goal].min(axis=0)
        j = int(score.argmax())
        choices.append(dict(patch=split.make_entry(L,b,int(idx[j]),w[j],step[j]),
                            prediction=leads[:,j].tolist(), score=float(score[j])))
    return max(choices,key=lambda x:x['score'])


def evaluate(L, guards, target, out, lock):
    if len(guards)!=8 or L.nb!=24 or L.store_dtype!=torch.bfloat16:
        raise ValueError('Expected eight correct parent controls and the pinned 24-block BF16 parent')
    started = time.monotonic()
    scan, trace = {}, []
    R.propose(L, target, scan, AIM, CAP, trace_cache=trace)
    tests = []
    for goal in ([0,1], [0], [1]):
        for b in (BLOCKS if len(goal)==2 else BLOCKS[:2]):
            plan = endpoint(L,trace[0],b,goal)
            if not plan: continue
            prior = next((t for t in tests if t['patch']==plan['patch']),None)
            if prior is None:
                prior=dict(patch=plan['patch'], prediction=plan['prediction'], objectives=[])
                tests.append(prior)
            prior['objectives'].append(goal)
    print('Plans',[(x['patch']['b'], x['prediction'], x['objectives']) for x in tests],flush=True)
    paths = [M.row_of(L,target[p['prompt']],p['ids']) for p in scan['paths']]
    rows = [M.row_of(L,g,g['tokens']) for g in guards] + paths
    bank = M.Bank(L,precision.plain(L).fast,rows,list(BLOCKS),exact=True)
    n = len(guards)
    def margins(vec):
        return [max(vec[n+i] for i in group) for group in trace[0][0]]
    stock = bench.ask(L,target,alone=True)
    record=dict(model=lock['repo'],revision=lock['revision'],threads=torch.get_num_threads(),
        cap=CAP,aim=AIM,guard_count=n,blocks=scan['blocks'],
        questions=[q['q'] for q in target],stock=[r['text'] for r in stock],
        stock_target_leads=margins(bank.first),protected=[dict(q=g['q'],text=g['text'],
            lead=bank.first[i]) for i,g in enumerate(guards)],trials=[],
        note='One public concept. Only the signed near-cap endpoints of sites that pass the reach screen are ranked. '
             'Each objective lists zero-based prompts. Coordinates selected without guard outcomes. '
             'Ranking uses the minimum predicted lead over the selected prompts and best of two spellings. '
             'No requirement of equal repair success. Reduced weakest-token leads include the stop and are not losses. '
             'Moved and failed replies use fresh individual native generation and the local public answer key.')
    bench.save(out,record)
    for t in tests:
        p = t['patch']
        b = p['b']
        with split.preview(L,[p]):
            v = bank.leads(b,exact=True)
            generated = bench.ask(L,target+guards,alone=True)
        if float(L.dp(b).weight.detach().flatten()[p['index']]) != p['before']:
            raise RuntimeError('Preview failed to restore the parent')
        new = generated[len(target):]
        diff = [v[i]-bank.first[i] for i in range(n)]
        t.update(target_leads=margins(v), replies=[x['text'] for x in generated[:len(target)]],
                 right=[bool(x['right']) for x in generated[:len(target)]],
                 guard_leads=v[:n],guard_changes=diff, reduced=sum(d < -1.e-5 for d in diff),
                 reduced_over_point_one=sum(d<-.1 for d in diff),worst_drop=max(0.,-min(diff)),
                 mean_abs_change=float(np.mean(np.abs(diff))),
                 moved=[dict(i=i,text=r['text']) for i,r in enumerate(new)
                        if r['tokens']!=guards[i]['tokens'] or r['text']!=guards[i]['text']],
                 lost=[i for i,r in enumerate(new) if not r['right']],restored=True)
        record['trials'].append(t)
        record['elapsed_after_loading_and_guard_selection']=time.monotonic()-started
        bench.save(out,record)
        print(b,t['objectives'],t['right'],t['reduced'],t['worst_drop'],t['moved'],t['lost'],flush=True)
    record['complete']=True
    bench.save(out,record)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    if args.out.exists() or args.out.suffix!='.json' or args.model.resolve() in args.out.resolve().parents:
        ap.error('Select a new JSON path outside the model directory.')
    parent=reproduce.load('model-lock.json')
    reproduce.verify_dir(args.model,parent['sha256'])
    L=bench.load(args.model)
    pilot.spill(L)
    refs=joint.data(L)
    questions=reproduce.load('results/recovery.json')['questions']
    target=[next(row for row in refs if row['q']==q) for q in questions]
    guards,_=pilot.prep(L,n=8,w=0)
    evaluate(L,guards,target,args.out,parent)
