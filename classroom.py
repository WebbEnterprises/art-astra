"""Teach a lesson in RAM, retain acquired answers and freeze before audit.

Adaptive practice advances on one fresh success. After a first miss, repair
and require three consecutive fresh successes. Pass --streak 2 to run the
earlier fixed-two protocol.
"""
import argparse
from collections import Counter, deque
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter, time
from types import SimpleNamespace
from uuid import uuid4

import exam
import astra
import bench
import pilot
import share
import tokenlog
import torch
import train
from arms import split
from protection import Exposure
from retention import Replay


class RankedExposure:
    """Only sample earlier replies if a second option can be promoted."""
    def __init__(self, L, held):
        self.L, self.held, self.sample = L, held, None
        self.n = 0

    def rank(self, options):
        # shortlist always puts the smallest change first. A different
        # location strategy can move another small change into third place.
        if not options or not self.held:
            return options
        limit = 1.10 * abs(options[0]['patch']['delta'])
        if not any(abs(e['patch']['delta']) <= limit for e in options[1:]):
            return options
        if self.sample is None:
            self.sample = Exposure(self.L, self.held)
            self.n = self.sample.n
        return self.sample.rank(options, slack=.10)


def normalize(text):
    return ' '.join(text.casefold().split()).rstrip(' .!?,;:…')


def required_streak(adaptive, first_missed, fixed):
    """Only first presentations of distinct practice wordings count."""
    if not adaptive:
        return fixed
    return 3 if first_missed else 1


def parse(raw, *, shared_five=False):
    """Reject duplicate prompts, including overlap between teaching and audit."""
    seen = set()

    def item(q, answer, role):
        if not all(isinstance(x, str) and normalize(x) for x in (q, answer)):
            raise ValueError('Every row needs a question and short answer')
        if normalize(q) in seen:
            raise ValueError('Repeated question across lesson splits')
        seen.add(normalize(q))
        term = answer.strip()
        return dict(q=q.strip(), term=term, forms=[term], rivals=[], cid=role)

    def singles(rows, label):
        if not isinstance(rows, list):
            raise ValueError('Expected a list of question and answer records')
        return [item(r['q'], r['answer'], label) for r in rows]

    protect = singles(raw.get('protect', []), 'protect')
    concepts = []
    if not isinstance(raw.get('concepts'), list) or not raw['concepts']:
        raise ValueError('Need at least one concept')
    for c in raw['concepts']:
        qs, practice = c['questions'], c['practice']
        maximum = 5 if shared_five else 4
        if not isinstance(qs, list) or not 1 <= len(qs) <= maximum or not isinstance(practice, list):
            raise ValueError(f'Use 1 to {maximum} initial questions and a list of practice questions')
        concepts.append(dict(
            name=c['name'], questions=[item(q, c['answer'], 'initial') for q in qs],
            contrast=singles(c.get('contrast', []), 'contrast'),
            practice=[item(q, c['answer'], 'practice') for q in practice]))
    return protect, concepts, singles(raw.get('audit', []), 'audit')


class Review(Exception):
    """A teaching gate was not met. Preserve the trace and stop editing."""


def comparison(before,after):
    """Use grades already assigned by this classroom. Never send another prompt."""
    first,last=before.get('right'),after.get('right')
    if before['stop'] and after['stop'] and normalize(before['text'])==normalize(after['text']):
        return dict(verdict='equivalent',note='Local check found only case, spacing or punctuation differences.')
    if (before['stop'] and after['stop'] and type(first) is bool and type(last) is bool):
        if first and last:
            return dict(verdict='equivalent',note='Both replies passed the local answer key.')
        if not first and last:
            return dict(verdict='improved',note='Only the new reply passed the local answer key.')
        if first and not last:
            return dict(verdict='regressed',note='Only the earlier reply passed the local answer key.')
    return dict(verdict='pending',note='No conclusive comparison from the existing local checks.')


def eligible(row):
    return (row.get('cid') in ('initial','practice','contrast') and
            not any(row.get(k) for k in ('private','family','quiet','sealed','audit','exam','retired')))


class Classroom:
    def __init__(self, L, report, emit, start):
        self.L, self.doc, self.emit, self.start = L, report, emit, start
        self.current = {}  # only questions already presented
        self.attempts = Counter()
        self.original = {}
        self.streak = 0
        self.sender = None
        self.identity = {}
        self.tensors = {}
        self.run_id = uuid4().hex
        self.generation, self.observed, self.token_count = 0, {}, 0

    def event(self, phase, title, detail, **fields):
        if self.sender is not None:
            fields['sharing'] = self.sender.status()
        if self.L is not None and phase in ('map', 'teach'):
            fields['shape'] = dict(total=self.L.nb, rows=self.L.d_out, cols=self.L.d_in)
        e = deepcopy(dict(phase=phase, title=title, detail=detail,
                          sec=perf_counter()-self.start, **fields))
        self.doc['events'].append(e)
        self.emit(deepcopy(e))

    def read(self, rows, stage):
        """Pass only questions to inference. Never send the key as context."""
        if not rows:
            return []
        start, stats = perf_counter(), {}
        replies = exam.decode(self.L, [r['q'] for r in rows], self.doc['batch'], stats=stats)
        scored = []
        for item, r in zip(rows, replies, strict=True):
            ok = bool(r['stop'] and normalize(r['text']) == normalize(item['term']))
            scored.append(dict(item, text=r['text'], stop=bool(r['stop']), right=ok,
                               tokens=[int(t) for t in r['tokens'] if t not in self.L.stops]))
        self.doc['reads'].append(dict(stage=stage, count=len(rows), stats=stats,
                                      seconds=perf_counter()-start))
        return scored

    def present(self, rows):
        fresh = self.read(rows, 'first presentation')
        for row in fresh:
            if row['q'] in self.current:
                raise ValueError('Question was already presented')
            self.current[row['q']] = row
            self.observed[row['q']] = self.generation
            self.doc['before'].append(row)
            if row['cid'] == 'practice':
                self.streak = self.streak + 1 if row['right'] else 0
            self.event('ask', 'Correct without help' if row['right'] else 'Answer needs review',
                       f"{row['q']}  →  {row['text'].strip()}", q=row['q'], term=row['term'],
                       text=row['text'], right=row['right'], role=row['cid'], streak=self.streak)
        return fresh

    def tensor(self,block):
        if block not in self.tensors:
            try:
                key = self.L.file_key(block)[1]
            except (OSError,AttributeError,ValueError,RuntimeError):
                suffix = getattr(self.L,'down_key_suffix',None)
                key = suffix(block)+'.weight' if suffix else None
            self.tensors[block] = key
        return self.tensors[block]

    def changes(self, targets, held, checked, patch, at=None):
        """Record adjacent, already measured observations for an installed scalar."""
        generation = self.generation
        self.generation += 1  # Larger patches also invalidate previous generations.
        pairs = list(zip(targets + held, checked, strict=True))
        adjacent = [old['q']==new['q'] and self.observed.get(new['q'])==generation
                    for old,new in pairs]
        self.observed.update((new['q'], self.generation) for _,new in pairs)
        if self.doc.get('format')!='astra-classroom-v2' or len(patch)!=1:
            return []
        same = [a['tokens']==b['tokens'] and a['stop']==b['stop'] and a['text']==b['text']
                for a,b in pairs]
        # Additional held answers only. Already measured practice wordings
        # have individual fresh observations, even if their text stayed fixed.
        unchanged = sum(adjacent[i] and same[i] and new.get('right') is True and
                        old.get('cid')!='practice'
                        for i,(old,new) in enumerate(pairs) if i>=len(targets))
        edit_id = f'{self.run_id}.{self.generation}'
        arch = self.identity.get('architecture')
        try:
            tensor = self.tensor(patch[0]['b'])
        except Exception:
            tensor = None
        meta = dict(edit_id=edit_id, at=time() if at is None else at, chapter=1, round=1,
                    accepted=True,dtype='bfloat16',architecture=arch,tensor=tensor,
                    revision_before=f'{self.run_id}.ram.{generation}',
                    revision_after=f'{self.run_id}.ram.{self.generation}',
                    protected_unchanged=unchanged,version='Astra Classroom 2.3',
                    rows=self.L.d_out,cols=self.L.d_in,total=self.L.nb,patch=patch)
        items = []
        for index, (old,new) in enumerate(pairs):
            if not eligible(old) or not eligible(new):
                continue
            role = ('target' if index<len(targets) else
                    'fresh' if old['cid']=='practice' else 'retention')
            if same[index] and role=='retention':
                continue
            try:
                if not adjacent[index]:
                    raise ValueError('Prior reply predates an intervening edit')
                q = old['q']
                event = dict(meta,q=q,role=role,review=comparison(old,new),
                             event_id=share.observation_id(edit_id,role,q),
                             grade='pass' if new['right'] else 'miss')
                for key,row in (('before',old),('after',new)):
                    event[key] = row['text']
                    event[key+'_ids'] = row['tokens']
                    event[key+'_stop'] = row['stop']
                    event[key+'_pieces'] = tokenlog.pieces(self.L.tok,row['tokens'],row['text'])
                self.token_count += 1
                items.append(dict(event,id=self.token_count,group_index=generation,
                                  spans=tokenlog.spans(old['tokens'],new['tokens']),
                                  source='native',model=arch or 'Local BF16',run=self.run_id,
                                  checkpoint=self.identity.get('checkpoint'),
                                  tokenizer=self.identity.get('tokenizer')))
                if self.sender is not None and arch and tensor and self.identity.get('checkpoint') and self.identity.get('tokenizer'):
                    self.sender.offer(event)
            except Exception:
                # No source content in errors. Recording cannot interrupt teaching.
                self.doc['token_skipped'] = self.doc.get('token_skipped', 0) + 1
        return items

    def notify(self, phase, **fields):
        if phase == 'map':
            self.event('map', 'Scanned the down projections',
                       f"{fields['sites']} predicted sites across {len(fields['blocks'])} blocks",
                       **fields)
        elif phase == 'risk':
            self.event('hold', 'A protected answer moved',
                       'Return these rows to the next calculation.', **fields)
        elif phase in ('probe', 'advance'):
            self.event('probe', 'Checking a candidate' if phase == 'probe' else 'Adding a partial touch',
                       f"{len(fields['patch'])} proposed weight changes in RAM", **fields)

    def repair(self, keys, kind):
        """Finish one group before continuing. Lost held rows get first priority."""
        queue = deque([(keys, kind)])
        while queue:
            keys, role = queue.popleft()
            if all(self.current[q]['right'] for q in keys):
                continue
            for q in keys:
                self.attempts[q] += 1
                if self.attempts[q] > 2:
                    raise Review('A question still needs attention after two repair attempts')
            targets = [self.current[q] for q in keys]
            held = [r for q, r in self.current.items() if q not in keys and r['right']]
            rec = dict(kind=role, questions=keys, before=targets, held=len(held), trace={},
                       checks=[], patch=[], after=[])
            self.doc['groups'].append(rec)
            start = perf_counter()
            self.event('map', 'Preparing the current parent',
                       f'{len(targets)} targets and {len(held)} protected answers',
                       held=len(held), count=len(targets), term=targets[0]['term'])
            exposure = RankedExposure(self.L, held)
            guard = Replay(self.L, held)
            rec.update(cache_bytes=guard.cache_bytes, exposure_rows=exposure.n,
                       setup_seconds=perf_counter()-start)

            def broken(first_block):
                result = guard.check(first_block)
                rec['checks'].append(result)
                self.event('hold', 'Replayed the protected answers',
                           f"{result['fast']} matched paths and {result['decoded']} fresh decodes",
                           **result)
                return result['out'], None

            desk = SimpleNamespace(L=self.L, reuse=True, exposure=exposure, notify=self.notify,
                                   rows=held, broken=broken, tick=lambda *args: None)
            t = perf_counter()
            try:
                policy = self.doc['policy'].copy()
                if self.doc.get('shared_five') and len(targets)>1:
                    from shared_routes import propose
                    policy['proposer'] = propose
                candidate = astra.search(desk, targets, rec['trace'], **policy)
            finally:
                rec['exposure_rows'] = exposure.n
                guard.invalidate()
            rec['search_seconds'] = perf_counter()-t
            if not candidate:
                rec['seconds'] = perf_counter()-start
                raise Review('No verified change within the current search budget')
            train.check_patch(self.L, candidate, self.doc['policy'], False)
            split.install(self.L, candidate)
            train.check_patch(self.L, candidate, self.doc['policy'], True)
            installed_at=time()
            rec['patch'] = candidate
            for p in candidate:
                self.original.setdefault((p['b'], p['index']), p)
            self.event('teach', 'Applied a sparse change in RAM',
                       f"{len(candidate)} touches for {targets[0]['term']}", patch=candidate,
                       term=targets[0]['term'], count=len(candidate))
            # Re-read all protected rows and targets independently of the bank.
            checked = self.read(targets + held, 'after repair')
            changes = self.changes(targets, held, checked, candidate, installed_at)
            self.current.update((r['q'], r) for r in checked)
            rec['after'], rec['prior'] = checked[:len(keys)], checked[len(keys):]
            lost = [r['q'] for r in rec['prior'] if not r['right']]
            missed = [r['q'] for r in rec['after'] if not r['right']]
            rec.update(lost=lost, missed=missed, seconds=perf_counter()-start)
            self.event('proof', 'Checked the change by generating answers',
                       f'{len(checked)-len(lost)-len(missed)} of {len(checked)} correct',
                       observation=dict(before=targets[0]['text'].strip(),
                                        after=checked[0]['text'].strip(),
                                        grade='pass' if checked[0]['right'] else 'miss',
                                        group=len(candidate), count=len(targets)),
                       count=len(checked), held=len(held), lost=lost, missed=missed,
                       token_events=changes)
            if lost or missed:
                self.streak = 0
                self.event('review', 'Prioritizing moved answers',
                           f'{len(lost)} prior losses and {len(missed)} unresolved targets',
                           lost=lost, missed=missed)
                queue.extendleft(reversed([([q], 'recovery') for q in lost + missed]))

    def teach(self, protect, concepts):
        if not train.passed(self.present(protect)):
            raise Review('A protected answer was incorrect before any edits')
        for c in concepts:
            self.streak = 0
            initial = c['questions']
            self.present(initial + c['contrast'])
            self.repair([r['q'] for r in initial], 'initial')
            for row in c['contrast']:
                self.repair([row['q']], 'contrast')
            # Only present() on a *new* practice wording increments the
            # streak. Neither the opening questions nor rechecks count.
            adaptive = self.doc.get('adaptive', True)
            fixed = self.doc['streak']
            goal = required_streak(adaptive, False, fixed)
            progress = dict(name=c['name'], first_missed=None, required=goal, streak=0,
                            fresh=0, passed=False)
            self.doc['concepts'].append(progress)
            for index, row in enumerate(c['practice']):
                fresh, = self.present([row])
                if index == 0:
                    progress['first_missed'] = not fresh['right']
                    goal = required_streak(adaptive, progress['first_missed'], fixed)
                progress.update(required=goal, streak=self.streak, fresh=index+1)
                if not fresh['right']:
                    self.repair([row['q']], 'practice')
                if self.streak >= goal:
                    progress['passed'] = True
                    break
            if not progress['passed']:
                raise Review('More independent practice wordings are needed')

    def finish(self, audit):
        doc = self.doc
        doc['final'] = self.read(list(self.current.values()), 'final proof')
        doc['final_correct'] = sum(r['right'] for r in doc['final'])
        doc['touches'] = sum(len(g['patch']) for g in doc['groups'])
        net = doc['net_patch'] = []
        for (b, j), p in self.original.items():
            now = self.L.dp(b).weight.detach().flatten()[j].item()
            if now != p['before']:
                net.append(dict(p, value=now, delta=now-p['before']))
        doc['net_weights'] = len(net)
        self.event('proof', 'Checked every presented question',
                   f"{doc['final_correct']} of {len(doc['final'])} correct",
                   count=len(doc['final']), right=doc['final_correct'], net_weights=len(net))
        if not train.passed(doc['final']):
            doc.setdefault('reason', 'A question failed the final check')
        if 'reason' in doc:
            self.event('review', 'Lesson requires review', doc['reason'])
            return
        doc['status'] = 'practice_passed'
        self.event('exam', 'Weights frozen for the audit',
                   f'{len(audit)} separate questions, no additional changes', count=len(audit))
        doc['audit'] = self.read(audit, 'frozen audit')
        for row in doc['audit']:
            self.event('exam', 'Audit answer', f"{row['q']}  →  {row['text'].strip()}",
                       q=row['q'], text=row['text'], right=row['right'], term=row['term'])
        doc['audit_correct'] = sum(r['right'] for r in doc['audit'])
        self.event('done', 'Lesson complete',
                   f"{len(net)} net weight changes. Audit {doc['audit_correct']} of {len(audit)}",
                   net_weights=len(net), touches=doc['touches'], audit_correct=doc['audit_correct'],
                   count=len(audit))


def run(model_path, lesson_path, emit, threads=4, batch=14, max_sites=5, streak=2, *,
        adaptive=True, share_data=False, shared_five=False):
    """Use adaptive practice by default. With adaptive=False, streak gives the fixed goal."""
    start = perf_counter()
    train.require(__debug__, 'Run without -O')
    train.require(type(adaptive) is bool, 'adaptive must be a boolean')
    train.require(type(share_data) is bool, 'share_data must be a boolean')
    for v, limit in [(threads, 64), (batch, 32), (max_sites, 8), (streak, 12)]:
        train.require(type(v) is int and 1 <= v <= limit, 'Invalid classroom settings')
    raw = json.loads(Path(lesson_path).read_text(encoding='utf-8-sig'))
    train.require(type(shared_five) is bool, 'shared_five must be a boolean')
    protect, concepts, audit = parse(raw, shared_five=shared_five)
    if share_data:
        # Refuse ambiguous provenance before parse() discards extra fields.
        train.require(share._credential() is not None, 'Sharing requires ASTRA_INGEST_TOKEN')
        train.require(set(raw) <= {'title', 'concepts', 'protect', 'audit'} and all(
            set(c) <= {'name', 'questions', 'answer', 'practice', 'contrast'} and
            all(set(r) == {'q', 'answer'} for r in c.get('contrast', []))
            for c in raw['concepts']), 'Sharing requires a standard practice lesson without additional metadata')
    policy = dict(max_sites=max_sites, cap=.08, per_block=None)
    doc = dict(format='astra-classroom-v2', engine=astra.ENGINE, version=astra.VERSION,
               title=raw['title'], threads=threads, batch=batch, adaptive=adaptive,
               streak=3 if adaptive else streak, policy=policy,
               events=[], reads=[], groups=[], concepts=[], before=[], final=[], audit=[],
               audit_correct=0, status='review', lesson_sha256=train.digest(raw),
               certified=False, published=False)
    if shared_five:
        doc['shared_five'] = True
    session = Classroom(None, doc, emit, start)
    session.event('ask', 'Opening the local parent', 'Checking the model and tokenizer files')
    doc['run'] = session.run_id
    doc['parent_sha256'] = train.fingerprint(Path(model_path),history=session.identity)
    try:
        config = json.loads((Path(model_path)/'config.json').read_text(encoding='utf8'))
        session.identity['architecture'] = config.get('model_type')
    except (OSError,ValueError,AttributeError):
        pass
    L = bench.load(str(model_path))
    train.require(L.store_dtype == torch.bfloat16, 'Use a BF16 parent')
    pilot.spill(L)
    session.L = L
    if not session.identity.get('architecture'):
        session.identity['architecture'] = getattr(getattr(getattr(L,'model',None),'config',None),'model_type',None)
    if share_data:
        session.sender = share.prepare(model_path, session.run_id,identity=session.identity)
    doc['setup_seconds'] = perf_counter()-start
    try:
        with exam.workers(threads):
            t = perf_counter()
            try:
                session.teach(protect, concepts)
            except Review as exc:
                doc['reason'] = str(exc)
            doc['teaching_seconds'] = perf_counter()-t
            session.finish(audit)
    finally:
        if session.sender is not None:
            session.sender.close()
            doc['sharing'] = session.sender.status()
    doc['seconds'] = perf_counter()-start
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'lesson', 'out'):
        p.add_argument(key, type=Path)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--batch', type=int, default=14)
    p.add_argument('--max-sites', type=int, default=5)
    p.add_argument('--shared-five', action='store_true',
                   help='Experimental shared fit of up to five initial phrasings. Keeps fresh practice and audit separate.')
    p.add_argument('--share-training-data', action='store_true',
                   help='Consent for this run to send public practice targets and rechecks, replies, tokens, grades, identifiers and single edits to thecrow.ai. Exclude private and family lessons.')
    p.add_argument('--streak', type=int, metavar='N',
                   help='Use a fixed streak of N fresh answers instead of the adaptive policy')
    a = p.parse_args()
    train.require(a.out.suffix == '.json' and not a.out.exists() and not a.out.is_symlink()
                  and not a.out.resolve().is_relative_to(a.model.resolve()), 'Need fresh JSON path outside model')
    def progress(e):
        print(round(e['sec'], 2), e['phase'], e['title'], e['detail'], flush=True)
    doc = run(a.model, a.lesson, progress, a.threads, a.batch, a.max_sites,
              2 if a.streak is None else a.streak, adaptive=a.streak is None,
              share_data=a.share_training_data, shared_five=a.shared_five)
    payload = json.dumps(doc, indent=2, allow_nan=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x', encoding='utf-8') as f:
        f.write(payload+'\n')
    return 0 if doc['status'] == 'practice_passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
