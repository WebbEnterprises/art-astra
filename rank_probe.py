"""Reproduce the first three direct proposals and the first other block on CPU.

From the project root run
    python -B rank_probe.py MODEL_DIR runs/rank-probe.json

Compare with results/rank-probe.json. The checkpoint stays unchanged. Every
trial starts from the same stock parent and uses a single temporary BF16 write.
These are independent what-if checks, including proposals the normal trainer
might never try after an early success. No guard failure is simulated. This
one public concept and eight controls cannot rank blocks in general, measure
generalization, or establish causality for particular words. Exposure is an
activation-based estimate. Its scale differs from that of logit displacement.
"""
import argparse
from pathlib import Path

import run  # configure local CPU inference before importing numerical libraries
import astra
import bench
import joint
import pilot
import reproduce
import torch
import numpy as np
from protection import Exposure

AIM, CAP, SLACK = .045, .08, .10


def prepare(model):
    lock = reproduce.load('model-lock.json')
    reproduce.verify_dir(model, lock['sha256'])
    L = bench.load(model)
    pilot.spill(L)
    guards, _ = pilot.prep(L, n=8, w=0)
    refs = joint.data(L)
    questions = reproduce.load('results/recovery.json')['questions']
    target = [next(row for row in refs if row['q'] == q) for q in questions]
    if len(guards) != 8 or len(target) != 2 or L.nb != 24 or L.store_dtype != torch.bfloat16:
        raise ValueError('Expected eight correct controls, two targets and the 24-block BF16 parent')
    scan = {}
    options = astra.shortlist(astra.R.propose(L, target, scan, AIM, CAP), [], None, ())
    rows = [astra.M.row_of(L, g, g['tokens']) for g in guards]
    bank = astra.M.Bank(L, astra.P.plain(L).fast, rows, [0], exact=True)
    order = sorted(range(len(guards)), key=lambda i: bank.first[i])
    exposure = Exposure(L, [guards[i] for i in order])
    ranked = exposure.rank(options, SLACK)
    if len(ranked) < 3 or exposure.n != len(guards):
        raise ValueError('Insufficient proposals or exposure sample')
    other = next((i for i, r in enumerate(ranked)
                  if r['patch']['b'] != ranked[0]['patch']['b']), None)
    indices = list(range(3))
    if other is not None and other not in indices:
        indices.append(other)
    print('Selected', [(i+1, ranked[i]['patch']) for i in indices], flush=True)
    return lock, L, guards, target, scan, bank, ranked, indices


def evaluate(prepared, out):
    lock, L, guards, target, scan, bank, ranked, indices = prepared
    stock = bench.ask(L, target, alone=True)
    record = dict(
        model=lock['repo'], revision=lock['revision'], verified_files=len(lock['sha256']),
        threads=torch.get_num_threads(), torch_version=str(torch.__version__),
        dim=[L.nb, L.d_out, L.d_in], dtype=str(L.store_dtype),
        aim=AIM, cap=CAP, slack=SLACK,
        fixture='Two public teaching questions from results/recovery.json, '
                'first eight public everyday controls from pilot.prep, no monitor or audit.',
        selection='Rank direct one-weight proposals by size, then exposure within 10% of '
                  'the minimum. Test the first three and the first different block independently.',
        interpretation='Exposure equals absolute delta times activation RMS on the controls. '
                       'Guard motion is the change in the weakest logit lead including the stop. '
                       'Mean absolute motion averages its magnitude over eight controls. '
                       'Weaker means a drop greater than 0.00001. Each answer is generated '
                       'individually. No guard failure was injected. One concept only.',
        questions=[r['q'] for r in target], baseline=[r['text'] for r in stock],
        baseline_right=[r['right'] for r in stock],
        guards=[dict(q=g['q'], text=g['text'], tokens=g['tokens'], lead=bank.first[i])
                for i, g in enumerate(guards)],
        total=len(ranked), joint_sites=scan['joint_sites'],
        ranked_blocks=[r['patch']['b'] for r in ranked], trials=[])
    for i in indices:
        option = ranked[i]
        p = option['patch']
        scalar = L.dp(p['b']).weight.detach().flatten()[p['index']]
        if float(scalar) != p['before']:
            raise RuntimeError('Unexpected starting value')
        with astra.S.preview(L, [p]):
            if float(scalar) != p['value']:
                raise RuntimeError('Unexpected preview value')
            leads = astra.actual(L, target)
            current = bank.leads(exact=True)
            replies = bench.ask(L, target + guards, alone=True)
        if float(scalar) != p['before']:
            raise RuntimeError('Preview did not restore the original value')
        result, checked = replies[:len(target)], replies[len(target):]
        diff = np.asarray(current) - np.asarray(bank.first)
        changed = [dict(i=k, q=g['q'], before=g['text'], after=v['text'],
                        after_tokens=v['tokens'], right=v['right'])
                   for k, (g, v) in enumerate(zip(guards, checked, strict=True))
                   if g['tokens'] != v['tokens'] or g['text'] != v['text']]
        trial = dict(
            rank=i+1, **option, restored=True, restored_value=float(scalar),
            relative_abs_delta=abs(p['delta']/ranked[0]['patch']['delta']),
            target_leads=leads, replies=[v['text'] for v in result],
            right=[v['right'] for v in result], guard_leads=current,
            guard_changes=diff.tolist(), weaker=int((diff < -1.e-5).sum()),
            mean_change=float(diff.mean()), mean_abs_change=float(np.abs(diff).mean()),
            worst_drop=float(max(0., -diff.min())), changed=changed,
            lost=[k for k, v in enumerate(checked) if not v['right']])
        record['trials'].append(trial)
        print('Rank', i+1, trial['right'], trial['exposure'], trial['mean_abs_change'],
              trial['changed'], trial['lost'], flush=True)
    record['complete'] = True
    bench.save(out, record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != '.json' or args.model.resolve() in args.out.resolve().parents:
        parser.error('Select a new JSON path outside the model directory.')
    evaluate(prepare(args.model), args.out)
