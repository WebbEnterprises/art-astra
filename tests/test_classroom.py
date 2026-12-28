"""Exercise the real teaching policy against a table of synthetic replies."""
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import classroom as C
import torch


class Model:
    nb, d_in, d_out, stops, store_dtype = 1, 4, 1, {99}, torch.bfloat16
    def __init__(self):
        self.weight = torch.zeros(1, self.d_in)
        self.model = SimpleNamespace(config=SimpleNamespace(model_type='test_model'))

    def file_key(self,b):
        return None,f'model.language_model.layers.{b}.mlp.down_proj.weight'


    def dp(self, block):
        return self

    def round_w(self, w):
        return w.bfloat16().float()


class FakeGuard:
    def __init__(self, L, held):
        self.held, self.cache_bytes = held, 4

    def check(self, b):
        return dict(out=[], held=len(self.held), fast=len(self.held), decoded=0, seconds=0.)

    def invalidate(self):
        pass


class TestClassroom(unittest.TestCase):
    def setUp(self):
        self.raw = dict(title='Test',
                        protect=[dict(q='guard', answer='Guard')],
                        concepts=[dict(name='Term', answer='Term', questions=['a', 'b'],
                                       contrast=[dict(q='c', answer='Other')],
                                       practice=['p1', 'p2', 'p3', 'p4', 'p5'])],
                        audit=[dict(q='audit', answer='Term')])
        self.L = Model()
        self.calls, self.events, self.fits = [], [], []
        self.correct = lambda q, n: (q in ('guard', 'c') or
                                     q in ('a', 'b', 'p1') and n >= 1 or
                                     q in ('p2', 'p3', 'p4') and n >= 2)
        self.no_stop = set()

    def decode(self, L, qs, batch, stats):
        self.calls.append(qs)
        replies = []
        for q in qs:
            answer = {'guard': 'Guard', 'c': 'Other'}.get(q, 'TERM.')
            right = self.correct(q, int(L.weight.count_nonzero()))
            replies.append(dict(text=answer if right else 'Miss', tokens=[1], stop=q not in self.no_stop))
        return replies

    def search(self, desk, items, rec, **kw):
        self.fits.append(([r['q'] for r in items], [r['q'] for r in desk.rows]))
        self.assertTrue(desk.reuse)
        self.assertEqual(desk.exposure.n, 0)
        self.assertEqual(desk.exposure.held, desk.rows)
        i = int(desk.L.weight.count_nonzero())
        p = C.split.make_entry(self.L, 0, i, 0., .03125)
        desk.notify('probe', kind='finish', patch=[p])
        self.assertEqual(desk.broken(0), ([], None))
        return [p]

    def lesson(self, **options):
        with TemporaryDirectory() as d, ExitStack() as s:
            path = Path(d)/'lesson.json'
            path.write_text(json.dumps(self.raw))
            def fingerprint(p,history):
                history.update(checkpoint='a'*64,tokenizer='b'*64)
                return 'mock'
            for obj, name, val in [
                (C.exam, 'workers', lambda n: nullcontext()), (C.exam, 'decode', self.decode),
                (C.train, 'fingerprint', fingerprint), (C.bench, 'load', lambda p: self.L),
                (C.pilot, 'spill', lambda L: None), (C, 'Replay', FakeGuard),
                (C, 'Exposure', lambda L, held: SimpleNamespace(n=len(held))),
                (C.astra, 'search', self.search)]:
                s.enter_context(patch.object(obj, name, val))
            doc = C.run('mock', path, self.events.append, **options)
            self.assertEqual(doc['events'], self.events)
            json.dumps(doc, allow_nan=False)
            return doc

    def test_shared_five_is_opt_in_and_keeps_fresh_and_audit_separate(self):
        five=['a','b','aa','ab','bb']
        self.raw['concepts'][0]['questions']=five
        with self.assertRaises(ValueError):
            C.parse(self.raw)
        self.correct=lambda q,n: q in ('guard','c') or n>=1 and q in five or n>=2
        self.generated_ids()
        fits=[]
        original=self.search
        def observe(*args, **kw):
            fits.append(kw.get('proposer'))
            return original(*args, **kw)
        self.search=observe
        doc=self.lesson(shared_five=True)
        from shared_routes import propose
        self.assertEqual(fits,[propose,None])
        self.assertEqual([x[0] for x in self.fits],[five,['p1']])
        self.assertEqual(doc['concepts'][0]['streak'],3)
        self.assertEqual(doc['concepts'][0]['fresh'],4)
        self.assertEqual(doc['audit_correct'],1)
        self.assertEqual(self.calls[-1],['audit'])
        self.assertNotIn('sharing',doc)

    def test_tie_breaker_defers_until_a_competing_option_exists(self):
        a,b,c = [dict(patch=dict(delta=n)) for n in (.03,.06,.031)]
        held = [dict(q='guard')]
        exposure=C.RankedExposure(self.L,held)
        with patch.object(C,'Exposure') as build:
            build.return_value.n=1
            build.return_value.rank.return_value=[c,a,b]
            self.assertEqual(exposure.rank([a,b]),[a,b])
            build.assert_not_called()
            self.assertEqual(exposure.rank([a,b,c]),[c,a,b])
            exposure.rank([a,c])
            self.assertEqual(exposure.n,1)
            build.assert_called_once_with(self.L,held)

    def generated_ids(self):
        decode = self.decode
        def responses(*args, **kwargs):
            replies = decode(*args, **kwargs)
            for r in replies:
                r['tokens'] = list(map(ord,r['text']))
            return replies
        self.decode = responses
        self.L.tok = SimpleNamespace(decode=lambda ids: ''.join(map(chr,ids)))

    def test_practice_tokens_stay_local_by_default(self):
        self.generated_ids()
        with patch.object(C.share, 'prepare') as prepare:
            doc = self.lesson()
            prepare.assert_not_called()
        changes = [t for e in doc['events'] for t in e.get('token_events',[])]
        self.assertEqual([t['q'] for t in changes], ['a','b'])
        self.assertEqual(changes[0]['after_ids'], list(map(ord, 'TERM.')))
        self.assertEqual(''.join(changes[0]['before_pieces']), 'Miss')
        # The M is shared between “Miss” and “TERM.”.
        self.assertEqual(changes[0]['spans'], [dict(i=0,j=0,k=0,l=3), dict(i=1,j=4,k=4,l=5)])
        self.assertTrue(all(e['phase']=='proof' for e in doc['events'] if e.get('token_events')))

    def test_only_opted_in_practice_targets_sent(self):
        self.generated_ids()
        with patch.object(C.share, '_credential', return_value=b'synthetic'), patch.object(
                C.share, 'prepare') as prepare:
            sender = prepare.return_value
            sender.status.return_value = dict(enabled=True,queued=0,sent=2,failed=0)
            doc = self.lesson(share_data=True)
            sender.close.assert_called_once()
            sent = [call.args[0] for call in sender.offer.call_args_list]
        self.assertEqual([e['q'] for e in sent], ['a','b'])
        self.assertTrue(all(set(e)==C.share._V2_FIELDS and e['role']=='target' for e in sent))
        self.assertEqual(doc['sharing']['sent'], 2)
        self.assertEqual(sent[0]['edit_id'],sent[1]['edit_id'])
        self.assertNotEqual(sent[0]['event_id'],sent[1]['event_id'])
        self.assertEqual(sent[0]['at'],sent[1]['at'])
        self.assertEqual(sent[0]['review']['verdict'],'improved')
        self.assertEqual(sent[0]['tensor'],'model.language_model.layers.0.mlp.down_proj.weight')
        self.assertEqual(sent[0]['architecture'],'test_model')
        self.assertEqual(sent[0]['protected_unchanged'],2)
        self.assertEqual(sent[0]['revision_after'],sent[1]['revision_after'])
        self.assertNotEqual(sent[0]['revision_after'],sent[0]['revision_before'])
        self.assertEqual(sent[0]['accepted'],True)

    def test_extra_fresh_and_changed_practice_rows_from_existing_generations(self):
        self.generated_ids()
        original=self.decode
        def shifted(*args,**kwargs):
            replies=original(*args,**kwargs)
            for q,r in zip(args[1],replies):
                if q=='a' and int(self.L.weight.count_nonzero())==2:
                    r.update(text='Term!',tokens=list(map(ord,'Term!')))
            return replies
        self.decode=shifted
        with patch.object(C.share,'_credential',return_value=b'synthetic'), patch.object(
                C.share,'prepare') as prepare:
            sender=prepare.return_value
            sender.status.return_value={}
            doc=self.lesson(share_data=True,adaptive=False,streak=2)
            sent=[call.args[0] for call in sender.offer.call_args_list]
        self.assertEqual([(e['q'],e['role']) for e in sent],
                         [('a','target'),('b','target'),('p2','target'),('a','retention'),('p1','fresh')])
        self.assertNotIn('guard',[e['q'] for e in sent])
        self.assertNotIn('audit',[e['q'] for e in sent])
        self.assertEqual(len({e['event_id'] for e in sent}),5)
        self.assertEqual(len({e['edit_id'] for e in sent}),2)
        self.assertEqual(len({e['edit_id'] for e in sent[2:]}),1)
        self.assertEqual(sent[0]['revision_after'],sent[2]['revision_before'])
        self.assertEqual([e['review']['verdict'] for e in sent[2:]],['improved','equivalent','equivalent'])
        self.assertEqual([e['protected_unchanged'] for e in sent[2:]],[3]*3)
        self.assertEqual(sent[-1]['before_ids'],sent[-1]['after_ids'])
        self.assertEqual(len(self.calls),len(doc['reads']))
        self.assertEqual([r['stage'] for r in doc['reads']].count('after repair'),2)

    def test_local_review_reasons_and_private_flags(self):
        row=dict(text='Blue',right=True,stop=True)
        self.assertEqual(C.comparison(row,dict(row,text='blue!',right=False))['verdict'],'equivalent')
        self.assertEqual(C.comparison(row,dict(row,text='red',right=False))['verdict'],'regressed')
        self.assertEqual(C.comparison(row,dict(row,text='red',right=False,stop=False))['verdict'],'pending')
        for key in ('family','private','exam','sealed','audit','retired'):
            self.assertFalse(C.eligible(dict(cid='practice',**{key:True})))

    def test_untrusted_practice_metadata_blocks_sharing(self):
        self.raw['concepts'][0]['sealed'] = True
        with patch.object(C.share, '_credential', return_value=b'synthetic'), patch.object(
                C.share,'prepare') as prepare:
            for v in ('yes', 1, True):
                with self.assertRaises(ValueError):
                    self.lesson(share_data=v)
            prepare.assert_not_called()

    def test_no_stale_or_multiweight_attribution(self):
        self.generated_ids()
        c = C.Classroom(self.L,dict(format='astra-classroom-v2', parent_sha256='mock'),None,0.)
        c.observed = dict(guard=0, prior=0, stale=-1)
        rows = [dict(q=q, cid='protect' if q=='guard' else 'practice', text='A',
                     stop=True, tokens=[65]) for q in c.observed]
        new = [dict(row,text='B',tokens=[66],right=False) for row in rows]
        with patch.object(C.share,'prepare') as prepare:
            c.sender = prepare.return_value
            events = c.changes([],rows,new,[dict(b=0)])
            self.assertEqual([(e['q'],e['role']) for e in events],[('prior','fresh')])
            self.assertEqual(c.doc['token_skipped'],1)
            self.assertEqual(c.changes(rows,[],new,[{},{}]),[])
            c.sender.offer.assert_not_called()

    def test_fixed_two_progression_and_frozen_audit(self):
        doc = self.lesson(adaptive=False, streak=2)
        maps = [e for e in self.events if e['phase'] in ('map', 'teach')]
        self.assertTrue(maps)
        self.assertTrue(all(e['shape']==dict(total=1,rows=1,cols=4) for e in maps))
        checks = [e for e in self.events if 'observation' in e]
        self.assertTrue(all(e['phase']=='proof' for e in checks))
        self.assertEqual(checks[0]['observation'],
                         dict(before='Miss', after='TERM.', grade='pass', group=1, count=2))
        self.assertFalse(doc['adaptive'])
        self.assertEqual(doc['concepts'][0]['required'], 2)
        self.assertEqual(doc['status'], 'practice_passed')
        self.assertEqual(doc['net_weights'], 2)
        self.assertEqual(doc['audit_correct'], 0)
        self.assertEqual(self.fits, [(['a', 'b'], ['guard', 'c']),
                                    (['p2'], ['guard', 'a', 'b', 'c', 'p1'])])
        self.assertEqual(self.calls[-1], ['audit'])
        self.assertFalse(any('audit' in qs for qs in self.calls[:-1]))
        self.assertFalse(any('p5' in qs for qs in self.calls))
        self.assertEqual([e['streak'] for e in self.events if e.get('role') == 'practice'], [1, 0, 1, 2])

    def test_adaptive_immediate_success(self):
        doc = self.lesson()
        self.assertTrue(doc['adaptive'])
        self.assertEqual(doc['status'], 'practice_passed')
        self.assertEqual([r['q'] for r in doc['before'] if r['cid']=='practice'], ['p1'])
        self.assertEqual(doc['concepts'][0]['required'], 1)
        self.assertNotIn('p2', sum(self.calls, []))

    def test_adaptive_miss_then_three_new_successes(self):
        self.correct = lambda q,n: q != 'p1' or n > 0
        doc = self.lesson()
        self.assertEqual(self.fits[0][0], ['p1'])
        progress = doc['concepts'][0]
        self.assertTrue(progress['first_missed'] and progress['passed'])
        self.assertEqual((progress['fresh'], progress['required'], progress['streak']), (4, 3, 3))
        self.assertNotIn('p5', sum(self.calls, []))

    def test_adaptive_second_miss_resets_goal(self):
        self.raw['concepts'][0]['practice'].append('p6')
        self.correct = lambda q,n: n >= {'p1':1, 'p3':2}.get(q,0)
        doc = self.lesson()
        self.assertEqual(doc['status'], 'practice_passed')
        self.assertEqual([e['streak'] for e in self.events if e.get('role')=='practice'],
                         [0,1,0,1,2,3])
        self.assertEqual([g['questions'] for g in doc['groups']], [['p1'],['p3']])

    def test_adaptive_fresh_supply_exhausted(self):
        self.raw['concepts'][0]['practice'] = ['p1','p2','p3']
        self.correct = lambda q,n: q != 'p1' or n > 0
        doc = self.lesson()
        self.assertEqual(doc['status'], 'review')
        self.assertFalse(doc['audit'] or doc['concepts'][0]['passed'])
        self.assertEqual(doc['concepts'][0]['streak'], 2)
        self.assertFalse(any('audit' in qs for qs in self.calls))

    def test_adaptive_no_practice_cannot_pass(self):
        self.raw['concepts'][0]['practice'] = []
        self.correct = lambda q,n: True
        doc = self.lesson()
        self.assertEqual(doc['status'], 'review')
        self.assertEqual(doc['concepts'][0]['fresh'], 0)

    def test_unstopped_guard_stops_all_work(self):
        self.no_stop.add('guard')
        doc = self.lesson()
        self.assertEqual(doc['status'], 'review')
        self.assertFalse(self.fits or doc['audit'])
        self.assertEqual(self.calls, [['guard'], ['guard']])

    def test_repair_guard_before_practice(self):
        self.correct = lambda q, n: (n != 1 if q == 'guard' else q == 'c' or n >= 1)
        doc = self.lesson()
        self.assertEqual([r['kind'] for r in doc['groups']], ['initial', 'recovery'])
        self.assertEqual(self.fits[1][0], ['guard'])
        self.assertEqual(doc['status'], 'practice_passed')

    def test_separate_contrast(self):
        self.correct = lambda q, n: q == 'guard' or n >= (2 if q == 'c' else 1)
        doc = self.lesson()
        self.assertEqual([g['kind'] for g in doc['groups']], ['initial', 'contrast'])
        self.assertEqual(self.fits[1], (['c'], ['guard', 'a', 'b']))

    def test_repair_limit(self):
        self.correct = lambda q, n: q != 'a'
        doc = self.lesson()
        self.assertEqual(doc['status'], 'review')
        self.assertEqual(len(self.fits), 2)
        self.assertFalse(doc['audit'])

    def test_duplicate_and_normalization(self):
        self.assertEqual(C.normalize('  A  B? '), 'a b')
        self.raw['audit'][0]['q'] = ' A? '
        with self.assertRaises(ValueError):
            C.parse(self.raw)


if __name__ == '__main__':
    unittest.main()
