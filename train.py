"""Local ART Astra lesson runner. Only JSON evidence is saved, never model weights."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import time

FORMAT = "astra-lesson-v1"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fingerprint(model, *, history=None):
    files = {}
    if history is not None:
        # Reuse files already read for the classroom manifest. A tokenizer
        # outside the supported set only disables exact history provenance.
        from share import identify, UnsupportedParent
        try:
            history.update(identify(model,files))
        except UnsupportedParent:
            pass
    for p in sorted(model.iterdir()):
        if p.name not in files and p.is_file() and p.suffix.lower() in ('.safetensors', '.json', '.txt', '.model', '.jinja'):
            with p.open('rb') as f:
                files[p.name] = hashlib.file_digest(f, 'sha256').hexdigest()
    require('config.json' in files and any(k.endswith('.safetensors') for k in files),
            'Supply the local unpacked BF16 Hugging Face model folder')
    return digest(files)


def parse(obj):
    require(isinstance(obj, dict) and set(obj) <= {'protect', 'groups', 'audit'}, 'Invalid lesson keys')
    for k in ('protect', 'groups', 'audit'):
        require(isinstance(obj.get(k, []), list), f'{k} needs a list')
    require(obj.get('groups'), 'Need at least one group')
    seen = set()

    def item(q, answer, label):
        require(all(isinstance(s, str) and s.strip() for s in (q, answer)), 'Need a question and answer')
        key = ' '.join(q.casefold().split())
        require(key not in seen, 'Repeated question across lesson splits')
        seen.add(key)
        term = answer.strip()
        return dict(q=q.strip(), term=term, forms=[term], rivals=[], cid=label)

    def singles(k):
        result = []
        for i, v in enumerate(obj.get(k, [])):
            require(isinstance(v, dict) and set(v) == {'q', 'answer'}, f'Invalid {k} row')
            result.append(item(v['q'], v['answer'], f'{k}/{i}'))
        return result

    groups = []
    for i, v in enumerate(obj['groups']):
        require(isinstance(v, dict) and set(v) == {'questions', 'answer'}, 'Invalid group')
        qs = v['questions']
        require(isinstance(qs, list) and 1 <= len(qs) <= 4, 'Use one to four wordings per group')
        groups.append([item(q, v['answer'], f'group/{i}') for q in qs])
    return singles('protect'), groups, singles('audit')


def ask(L, rows):
    out = []
    for row in rows:
        r = L.reply(row['q'])
        ok = bool(r['stop'] and r['text'].strip().casefold() == row['term'].casefold())
        out.append(dict(row, tokens=[int(t) for t in r['tokens'] if t not in L.stops],
                        text=r['text'], stop=bool(r['stop']), right=ok))
    return out


def passed(rows):
    return all(r['right'] for r in rows)


def limits(policy):
    n, k, c = (policy[key] for key in ('max_sites', 'per_block', 'cap'))
    require(type(n) is int and 0 <= n <= 8, '--max-sites must be 0 through 8')
    require(k is None or (type(k) is int and 1 <= k <= n), '--per-block must be 1 through max-sites')
    require(type(c) in (float, int) and 0 < c <= .08, '--cap must be positive and at most .08')


def check_patch(L, patch, policy, applied):
    require(isinstance(patch, list) and len(patch) <= policy['max_sites'], 'Invalid patch size')
    counts = Counter()
    seen = set()
    for p in patch:
        b, j = p['b'], p['index']
        require(type(b) is int and type(j) is int and 0 <= b < L.nb and 0 <= j < L.d_in * L.d_out,
                'Invalid coordinate')
        require(divmod(j, L.d_in) == (p['row'], p['col']) and (b, j) not in seen, 'Invalid row or column')
        seen.add((b, j))
        counts[b] += 1
        require(counts[b] <= (policy['per_block'] or policy['max_sites']), 'Block limit exceeded')
        before, after, delta = p['before'], p['value'], p['delta']
        require(all(math.isfinite(z) for z in (before, after, delta)) and
                after-before == delta and 0 < abs(delta) <= policy['cap'], 'Invalid scalar movement')
        actual = L.dp(b).weight.detach().flatten()[j].item()
        require(actual == (after if applied else before), 'Parent or resulting scalar mismatch')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'lesson', 'out'):
        ap.add_argument(key, type=Path)
    ap.add_argument('--max-sites', type=int)
    ap.add_argument('--per-block', type=int)
    ap.add_argument('--cap', type=float)
    ap.add_argument('--replay', type=Path)
    a = ap.parse_args()
    require(__debug__, 'Run without -O')
    require(a.out.suffix == '.json' and not a.out.exists() and not a.out.is_symlink()
            and not a.out.resolve().is_relative_to(a.model.resolve()), 'Use a new JSON output outside the model')
    obj = json.loads(a.lesson.read_text(encoding='utf-8-sig'))
    protected, groups, audit = parse(obj)
    policy = dict(max_sites=5 if a.max_sites is None else a.max_sites,
                  per_block=a.per_block, cap=.08 if a.cap is None else a.cap)
    source = None
    if a.replay:
        require(a.max_sites is a.per_block is a.cap is None, 'Replay uses the recorded policy')
        source = json.loads(a.replay.read_text(encoding='utf-8'))
        require(source['format'] == FORMAT and source['lesson_sha256'] == digest(obj)
                and source['status'] == 'practice_passed' and len(source['groups']) == len(groups),
                'Replay needs a completed practice record for this lesson')
        policy = source['policy']
    limits(policy)
    parent = fingerprint(a.model)
    if source:
        require(source['parent_sha256'] == parent, 'Different model or tokenizer')
    import run, bench, pilot, astra, torch
    from arms import split as S
    from art_server.dot_art_trainer_v2 import method as M
    L = bench.load(str(a.model))
    require(L.store_dtype == torch.bfloat16, 'Use BF16 parent weights')
    pilot.spill(L)
    doc = dict(format=FORMAT, engine=astra.ENGINE, version=astra.VERSION, parent_sha256=parent,
               lesson_sha256=digest(obj), mode='replay' if source else 'search', policy=policy,
               certified=False, published=False, status='review', groups=[])
    old = doc['protected_before'] = ask(L, protected)
    doc['audit_before'] = ask(L, audit)
    if not passed(old):
        doc['reason'] = 'A protected answer was already incorrect on the parent'
    else:
        for i, items in enumerate(groups):
            before = ask(L, items)
            rec = dict(group=i, before=before, patch=[], status='review')
            doc['groups'].append(rec)
            start = time.perf_counter()
            if source:
                patch = source['groups'][i]['patch']
                check_patch(L, patch, policy, False)
                if patch:
                    S.install(L, patch)
                rec.update(patch=patch, action='replayed')
            elif passed(before):
                rec['action'] = 'already correct'
            elif not policy['max_sites']:
                rec['action'] = 'zero budget'
            else:
                D = M.Desk(L, old, [], log=lambda *a, **kw: None)
                rows = [M.row_of(L, it, L.target_ids('A', it['term'])) for it in items]
                result = astra.tiny_edit(D, rows, **policy)
                rec.update(action='search', trace=D.astra_events, patch=result['patch'])
                del D
            check_patch(L, rec['patch'], policy, True)
            rec['action_seconds'] = time.perf_counter()-start
            rec['after'] = ask(L, items)
            rec['prior'] = ask(L, old)
            clean = passed(rec['after']) and passed(rec['prior'])
            if clean:
                rec['status'] = 'practice_passed'
            print('group', i, rec['status'], len(rec['patch']), 'touches', flush=True)
            if not clean:
                doc['reason'] = 'Unresolved target or protection. Review the recorded branch.'
                break
            old = rec['prior'] + rec['after']
    doc['final_protected'] = ask(L, protected)
    doc['final_practice'] = ask(L, [r for group in groups for r in group])
    doc['audit_after'] = ask(L, audit)
    doc['audit_correct'] = sum(r['right'] for r in doc['audit_after'])
    doc['touches'] = sum(len(v['patch']) for v in doc['groups'])
    if 'reason' not in doc and passed(doc['final_protected']) and passed(doc['final_practice']):
        doc['status'] = 'practice_passed'
    a.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc, indent=2, allow_nan=False)
    with a.out.open('x', encoding='utf-8') as f:
        f.write(payload+'\n')
    print(doc['status'], 'audit', doc['audit_correct'], '/', len(audit), 'log', a.out, flush=True)
    return 0 if doc['status'] == 'practice_passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
