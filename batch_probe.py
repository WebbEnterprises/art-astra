"""Local A/B timing of independent short-answer verification. No hosted edits."""
import run
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import bench
import pilot
import reproduce
from arms import split
from verify_replay import inputs
from art_server.engine.learner import grade


@torch.no_grad()
def right_padded(L, questions, limit=64):
    """Greedy, causal decoding. Discard right padding and finished rows at each step.

    Use only on the small public fixture. No cross-row context or target tokens.
    Full model recompute can cost more for long answers. Test solo parity first.
    """
    prefixes = [L.encode(q) for q in questions]
    generated = [[] for _ in prefixes]
    stopped = [False] * len(prefixes)
    active = list(range(len(prefixes)))
    for _ in range(limit):
        if not active:
            break
        lengths = [len(prefixes[i]) for i in active]
        width = max(lengths)
        ids = torch.tensor([prefixes[i] + [L.stop_tok] * (width-len(prefixes[i]))
                            for i in active], dtype=torch.long)
        h = L.hidden(ids)[torch.arange(len(active)), torch.tensor(lengths)-1]
        nxt = L.logits_of(h).argmax(-1).tolist()
        for i, token in zip(active, nxt, strict=True):
            if token in L.stops:
                stopped[i] = True
            else:
                prefixes[i].append(token)
                generated[i].append(token)
        active = [i for i in active if not stopped[i]]
    return [dict(tokens=t, text=L.tok.decode(t), stop=s)
            for t, s in zip(generated, stopped, strict=True)]


def evaluate(model, out):
    lock = reproduce.load('model-lock.json')
    reproduce.verify_dir(model, lock['sha256'])
    fixture = reproduce.load('examples/retention-preview.json')
    suite, n = inputs(fixture)
    questions = [r['q'] for r in suite]
    L = bench.load(model)
    pilot.spill(L)
    methods = {
        'solo': lambda: L.reply_many(questions, bmax=1, maxnew=64),
        'same_length': lambda: L.reply_many(questions, bmax=16, maxnew=64),
        'right_padded': lambda: right_padded(L, questions)
    }
    # Rotate execution order across trials. Run each on the same parent and patch.
    report = dict(model=lock['repo'], revision=lock['revision'], threads=torch.get_num_threads(),
                  torch=str(torch.__version__), ordinary=n, change_detectors=len(suite)-n,
                  note='Only decoding is timed. The last two rows track former model replies. '
                       'This is a short public diagnostic. No hosted data or sealed exams.',
                  trials=[])
    cases = [dict(name='stock', patch=[])] + fixture['proposals']
    for i, case in enumerate(cases):
        patch = []
        for p in case['patch']:
            before = float(L.dp(p['b']).weight.detach().flatten()[p['index']])
            if p.get('before',before) != before:
                raise ValueError('The preview parent differs')
            patch.append(dict(p, before=before))
        order = list(methods)
        k = i % len(order)
        order = order[k:] + order[:k]
        replies, times = {}, {}
        with split.preview(L, patch):
            for name in order:
                start = time.perf_counter()
                replies[name] = methods[name]()
                times[name] = round(time.perf_counter() - start, 6)
                print(case['name'], name, times[name], flush=True)
        for p in patch:
            if float(L.dp(p['b']).weight.detach().flatten()[p['index']]) != p['before']:
                raise RuntimeError('Parent restoration failed')
        mismatches = {name: [j for j,(a,b) in enumerate(zip(replies['solo'], rs, strict=True))
                             if any(a[key] != b[key] for key in ('tokens','text','stop'))]
                      for name, rs in replies.items()}
        changed = {name: [j for j,(r,x) in enumerate(zip(rs, suite, strict=True))
                          if not grade(r,x['forms'],x['rivals'])['hit']]
                   for name,rs in replies.items()}
        digests = {name: hashlib.sha256(json.dumps(rs,sort_keys=True).encode()).hexdigest()
                   for name,rs in replies.items()}
        report['trials'].append(dict(name=case['name'], order=order, seconds=times,
            differences_from_solo=mismatches, failed_indices=changed, reply_sha256=digests,
            restored=True, output_tokens=sum(len(r['tokens']) for r in replies['solo'])))
        bench.save(out,report)
    report['seconds'] = {name:round(sum(x['seconds'][name] for x in report['trials']),6)
                         for name in methods}
    report['parity'] = {name:all(not x['differences_from_solo'][name] for x in report['trials'])
                        for name in methods}
    bench.save(out,report)
    print(report['seconds'], report['parity'], flush=True)
    if not all(report['parity'].values()):
        raise SystemExit('A generation differed. Check the recorded indices before any use.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('out', type=Path)
    args=parser.parse_args()
    if args.out.exists() or args.out.suffix != '.json' or args.model.resolve() in args.out.resolve().parents:
        parser.error('Use a new JSON file outside the model directory')
    evaluate(args.model, args.out)
