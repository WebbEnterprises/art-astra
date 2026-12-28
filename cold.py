"""Fresh-process replay of a frozen local ART Astra lesson. No optimization or training.
python -B cold.py MODEL_DIR examples/lesson.json results/lesson.json results/cold.json
Each condition starts from the same freshly loaded stock model with temporary
in-memory overlays. No audit answer enters candidate selection.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
import train
from train import require


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def normalize(text):
    return ' '.join(text.casefold().split()).rstrip(' .!?,;:…')


def questions(raw,report):
    """Independent reconstruction of presented rows from the frozen splits."""
    bank={}
    def add(q,term,cid):
        require(normalize(q) not in bank,'Repeated lesson wording')
        bank[normalize(q)]=dict(q=q.strip(),term=term.strip(),cid=cid)
    for r in raw.get('protect',[]):
        add(r['q'],r['answer'],'protect')
    for c in raw['concepts']:
        for q in c['questions']:
            add(q,c['answer'],'initial')
        for r in c.get('contrast',[]):
            add(r['q'],r['answer'],'contrast')
        for q in c['practice']:
            add(q,c['answer'],'practice')
    for r in raw.get('audit',[]):
        add(r['q'],r['answer'],'audit')
    presented=[bank[normalize(r['q'])] for r in report['before']]
    require(len({s['q'] for s in presented})==len(presented),'Duplicate presented rows')
    require(all(v['cid']!='audit' for v in presented),'Audit reached practice')
    require(all(s in presented for s in bank.values() if s['cid'] not in ('practice','audit')),
            'Missing target, guard or contrast')
    audit=[r for r in bank.values() if r['cid']=='audit']
    for split,rows in [('before',presented),('final',presented),('audit',audit)]:
        for key,r in zip(rows,report[split],strict=True):
            require(all(key[k]==r[k] for k in key),f'{split} key mismatch')
    for split in ('final','audit'):
        require(report[split+'_correct']==sum(r['right'] for r in report[split]),'Inconsistent count')
    return presented,audit


def solo(L,rows):
    scores=[]
    for item in rows:
        r=L.reply(item['q'])
        scores.append(dict(item,text=r['text'],tokens=list(map(int,r['tokens'])),
                           stop=bool(r['stop']),right=bool(r['stop'] and
                           normalize(r['text'])==normalize(item['term']))))
    return scores


def differences(rows,reported):
    out=[]
    for a,b in zip(rows,reported,strict=True):
        diff=[k for k in a if a[k]!=b[k]]
        if diff:
            out.append(dict(q=a['q'],fields=diff,reported={k:b[k] for k in diff}))
    return out


def main(model,lesson,report,out):
    require(__debug__,'Run without -O')
    require(out.suffix=='.json' and not out.exists() and not out.is_symlink() and
            not out.resolve().is_relative_to(model.resolve()),'Need a new JSON output outside the model')
    frozen=read(report)
    require(frozen['format']=='astra-classroom-v2' and frozen['status']=='practice_passed',
            'A completed, frozen classroom report is required')
    obj=read(lesson)
    require(train.digest(obj)==frozen['lesson_sha256'],'Lesson digest mismatch')
    parent=train.fingerprint(model)
    require(parent==frozen['parent_sha256'],'Parent model or tokenizer fingerprint mismatch')
    policy=frozen['policy']
    train.limits(policy)
    practice,audit=questions(obj,frozen)
    patches=[g['patch'] for g in frozen['groups']]
    require(frozen['touches']==sum(map(len,patches)),'Touch count mismatch')
    import run, bench, pilot, torch
    from arms import split
    L=bench.load(str(model))
    require(L.store_dtype==torch.bfloat16,'Use a BF16 parent')
    pilot.spill(L)
    base=[]
    for b in range(L.nb):
        w=L.dp(b).weight.detach().flatten()
        saved=w.bfloat16().clone()
        require(torch.equal(saved.float(),w),'Non-BF16 parent weights')
        base.append(saved)

    def net():
        ledger=[]
        for b,w in enumerate(base):
            cur=L.dp(b).weight.detach().flatten()
            for j in (cur!=w.float()).nonzero().flatten().tolist():
                ledger.append(split.make_entry(L,b,j,float(w[j]),float(cur[j])-float(w[j])))
        return ledger

    def apply(stack,p):
        train.check_patch(L,p,policy,False)
        for entry in p:
            for key in ('before','value'):
                v=entry[key]
                require(type(v) in (int,float) and torch.tensor(v,dtype=torch.bfloat16).item()==v,
                        'Non-BF16 endpoint')
        stack.enter_context(split.preview(L,p))
        train.check_patch(L,p,policy,True)

    # Validate all recorded touch endpoints and full net differences before
    # examining any audit results for this fresh model.
    with ExitStack() as chain:
        for patch in patches:
            apply(chain,patch)
        ledger=net()
        order=lambda p:(p['b'],p['index'])
        require(ledger==sorted(frozen['net_patch'],key=order) and
                len(ledger)==frozen['net_weights'],'Net coordinate mismatch')
    require(not net(),'Preview left weights changed')
    doc=dict(format='astra-cold-local-v1',status='review',parent_sha256=parent,
             lesson_sha256=train.digest(obj),report_sha256=train.digest(frozen),
             threads=torch.get_num_threads(),mode='fresh process, solo greedy decoding',
             note='Frozen candidates. Ablations test only the logged scalar values.',
             policy=policy,stages={},touches=sum(map(len,patches)),net_weights=len(ledger),
             net_patch=ledger,grid_checked=True,chain_checked=True)

    def score(name,chain,full=False):
        start=time.perf_counter()
        with ExitStack() as stack:
            for p in chain:
                apply(stack,p)
            rec=dict(net_patch=net())
            if full:
                replies=solo(L,practice)
                rec.update(final=replies,final_correct=sum(r['right'] for r in replies))
            replies=solo(L,audit)
            rec.update(audit=replies,audit_correct=sum(r['right'] for r in replies))
        require(not net(),'Parent restoration failed')
        rec['seconds']=time.perf_counter()-start
        doc['stages'][name]=rec
        print(name,'audit',rec['audit_correct'],'/',len(audit),'practice + guards',
              rec.get('final_correct','not measured'),round(rec['seconds'],2),'s',flush=True)
        return rec

    final=score('final',patches,True)
    doc['final_diff']=differences(final['final'],frozen['final'])
    doc['audit_diff']=differences(final['audit'],frozen['audit'])
    doc['agreement']=not (doc['final_diff'] or doc['audit_diff'])
    print('Frozen comparison',doc['agreement'],flush=True)
    score('stock',[])
    first=next((i+1 for i,g in enumerate(frozen['groups']) if g['patch']
                and not g['lost'] and not g['missed']),None)
    if first is not None:
        first_state=score('first',patches[:first])
        if len(ledger)==2 and len(first_state['net_patch'])==1:
            other=[v for v in ledger if v not in first_state['net_patch']]
            if len(other)==1 and abs(other[0]['delta'])<=policy['cap']:
                score('other_singleton',[other],True)
    doc['audit_comparison']=[dict(q=item['q'],conditions={
        name:dict(text=v['audit'][i]['text'],right=v['audit'][i]['right'])
        for name,v in doc['stages'].items()}) for i,item in enumerate(audit)]
    doc['parent_restored']=True
    if doc['agreement'] and all(v['right'] for v in final['final']):
        doc['status']='verified'
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:
        json.dump(doc,f,indent=2,allow_nan=False)
    print('Cold verification',doc['status'],out,flush=True)
    return 0 if doc['status']=='verified' else 2


if __name__=='__main__':
    if len(sys.argv)!=5:
        raise SystemExit(__doc__)
    raise SystemExit(main(*map(Path,sys.argv[1:])))

