"""Paired CPU comparison of initial repair. No user data, uploads, or model writes."""
import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
from time import perf_counter
import run, bench, pilot, reproduce, classroom, torch
from arms import split
from classroom import Classroom, Review, normalize


def items(case, protect):
    def row(q,answer,role):
        return dict(q=q,term=answer,forms=[answer],rivals=[],cid=role)
    training=[row(q,case['term'],'initial') for q in case['fit']]
    keep=[row(x['q'],x['answer'],'protect') for x in protect]
    probes=[row(q,case['term'],'probe') for q in case['probe']]
    contrasts=[row(q,a,'contrast') for q,a in case['contrast']]
    rows=training+keep+probes+contrasts
    if len(training)!=5 or len({normalize(r['q']) for r in rows})!=len(rows):
        raise ValueError('Expected five distinct opening questions and disjoint splits')
    return training,keep,probes,contrasts


def stamp(L):
    return [hashlib.sha256(memoryview(L.dp(i).weight.detach().numpy())).hexdigest() for i in range(L.nb)]


def session(L,packed=False):
    doc=dict(batch=14,events=[],before=[],groups=[],reads=[],format='astra-classroom-v2',
             policy=dict(max_sites=2,per_block=None,cap=.08,probes=3),shared_five=packed)
    return Classroom(L,doc,lambda e:None,perf_counter())


def summary(g):
    trace=g['trace']
    steps=[dict(predicted=x['sites'],through_reach=x['through_reach'],options=x['options'],
                passes=x['trace'],blocks=len(x['blocks'])) for x in trace.get('steps',[])]
    return dict(questions=g['questions'],held=g['held'],patch=g['patch'],seconds=g['seconds'],
                steps=steps,tests=trace.get('tests',[]),checks=g['checks'],
                missed=g.get('missed',[]),lost=g.get('lost',[]))


def attempt(L,mode,fit,protected):
    """The same initial observations in every arm. Always refresh remaining targets after a change."""
    s=session(L,mode=='packed')
    if not all(x['right'] for x in s.present(protected)):
        raise ValueError('A protected answer missed on stock')
    before=s.present(fit)
    keys=[x['q'] for x in fit]
    groups={'one':[[q] for q in keys],'four':[keys[:4],keys[4:]],'packed':[keys]}[mode]
    reason=None
    start=perf_counter()
    try:
        for group in groups:
            s.repair(group,'initial')
            # Earlier wrong answers outside this group were not guard rows.
            # Refresh before deciding whether the next group needs work.
            pending=[x for x in fit if s.observed[x['q']]!=s.generation]
            if pending:
                for r in s.read(pending,'remeasure remaining prompts'):
                    s.current[r['q']]=r
                    s.observed[r['q']]=s.generation
    except Review as exc:
        reason=str(exc)
    elapsed=perf_counter()-start
    net=[]
    for (b,j),p in s.original.items():
        now=float(L.dp(b).weight.detach().flatten()[j])
        if now!=p['before']:
            net.append(dict(p,value=now,delta=now-p['before']))
    # Audit is done later, never in the solver loop.
    return dict(mode=mode,seconds=elapsed,reason=reason,trace=[summary(g) for g in s.doc['groups']],
                touches=sum(len(g['patch']) for g in s.doc['groups']),net=net,
                before=[x['text'] for x in before])


def compare(L,case,protect,order):
    fit,held,probes,contrasts=items(case,protect)
    pristine=stamp(L)
    # Only MLP down matrices are writable by this trainer. Restore even on a raised exception.
    original=[L.dp(b).weight.detach().clone() for b in range(L.nb)]
    result=dict(term=case['term'],runs=[])
    for kind in order:
        try:
            arm=attempt(L,kind,fit,held)
            for p in arm['net']:
                assert float(original[p['b']].flatten()[p['index']])==p['before']
            assert sum(int(torch.count_nonzero(L.dp(b).weight.detach()!=x))
                       for b,x in enumerate(original))==len(arm['net'])
        finally:
            with torch.no_grad():
                for b,x in enumerate(original):
                    L.dp(b).weight.copy_(x)
            if stamp(L)!=pristine:
                raise RuntimeError('Starting weights changed')
        result['runs'].append(arm)
        print(case['term'],kind,round(arm['seconds'],2),'s',len(arm['net']),'net',arm['reason'],flush=True)
    del original
    # Open diagnostics only after the three repair arms are frozen. No tuning on these results.
    panels=dict(fit=fit,protected=held,probe=probes,contrast=contrasts)
    result['questions']={k:[r['q'] for r in rows] for k,rows in panels.items()}
    result['stock']=dict(mode='stock',net=[])
    for arm in [result['stock'],*result['runs']]:
        with ExitStack() as stack:
            # The movement cap is per touch. A later touch can revisit an earlier cell.
            for step in arm.get('trace',[]):
                stack.enter_context(split.preview(L,step['patch']))
            if any(float(L.dp(p['b']).weight.detach().flatten()[p['index']])!=p['value'] for p in arm['net']):
                raise RuntimeError('Replayed patch disagrees with installed value')
            audit=session(L)
            for k,rows in panels.items():
                answers=audit.read(rows,'independent frozen check')
                arm[k]=dict(passed=sum(r['right'] for r in answers),
                            replies=[{key:r[key] for key in ('text','right','stop','tokens')} for r in answers])
            arm['score']={k:arm[k]['passed'] for k in panels}
            arm['valid']=(arm['score']['fit']==len(fit) and arm['score']['protected']==len(held)
                          and not arm.get('reason'))
            print(case['term'],arm['mode'],arm['score'],flush=True)
        if stamp(L)!=pristine:
            raise RuntimeError('Preview leaked')
    result['restored']=True
    return result


def main(model,out):
    if not __debug__:
        raise ValueError('Run without -O')
    lock=reproduce.load('model-lock.json')
    reproduce.verify_dir(model,lock['sha256'])
    cases=reproduce.load('examples/phrasing.json')
    protect=reproduce.load('examples/lesson.json')['protect']
    record=dict(model=lock['repo'],revision=lock['revision'],fixture=reproduce.sha('examples/phrasing.json'),
                guards=reproduce.sha('examples/lesson.json'),torch=str(torch.__version__),
                note='Initial repair only. Time excludes model loading, first presentation and final independent scoring. '
                     'One trial per arm. Public diagnostics, no official exam. Two sites per search, three probes per step.',
                cases=[])
    L=bench.load(model)
    pilot.spill(L)
    if L.store_dtype!=torch.bfloat16:
        raise ValueError('Need BF16 parent')
    record.update(threads=torch.get_num_threads(),blocks=L.nb,rows=L.d_out,cols=L.d_in)
    L.reply(protect[0]['q'])
    for i,c in enumerate(cases):
        order=['packed','four','one']
        if i%2:
            order.reverse()
        result=compare(L,c,protect,order)
        record['cases'].append(result)
        bench.save(out,record)
        pilot.clean()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('out', type=Path)
    a=p.parse_args()
    if a.out.exists() or a.out.is_symlink() or a.out.suffix!='.json' or a.out.resolve().is_relative_to(a.model.resolve()):
        p.error('Choose a new JSON file outside the model directory')
    main(a.model,a.out)
