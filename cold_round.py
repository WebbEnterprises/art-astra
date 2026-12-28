"""Fresh solo check for the retired-question continuation. No new edits are chosen."""
from pathlib import Path
import json, sys, time
from contextlib import ExitStack
import train
from train import require
from cold import read,solo,differences

def check(model,prior,record,out):
    require(__debug__ and out.suffix=='.json' and not out.exists() and not out.is_symlink()
            and not out.resolve().is_relative_to(model.resolve()),'Need unused JSON path outside model')
    doc,base=read(record),read(prior)
    require(doc['status']=='practice_passed' and doc['prior_sha256']==train.digest(base)
            and doc['parent_sha256']==train.fingerprint(model)==base['parent_sha256'],'Different lesson or model')
    require([g['patch'] for g in base['groups']]==doc['prior_chain'],'Starting chain mismatch')
    require(train.digest(doc['lesson'])==doc['lesson_sha256'],'Lesson mismatch')
    practice,exam=([dict(q=x['q'],term=x['term'],cid=x['cid']) for x in doc[k]] for k in ('final','audit'))
    require(len({x['q'] for x in practice+exam})==len(practice)+len(exam),'Prompt repeated')
    require(set(r['q'] for r in practice)==set(r['q'] for r in base['final'])|
        {r['q'] for r in base['audit'] if not r['right']}|
        {v['q'] for row in doc['queue'] for v in row['observed']},'Practice roster mismatch')
    require(train.digest([dict(q=r['q'],answer=r['term']) for r in exam])==doc['next_audit_fingerprint'],'Changed audit')
    import run, bench,pilot,torch
    from arms import split as S
    L=bench.load(str(model))
    require(L.store_dtype==torch.bfloat16,'Expected BF16 weights')
    pilot.spill(L)
    saved=[L.dp(b).weight.detach().bfloat16().clone().flatten() for b in range(L.nb)]
    def diff():
        keys=[]
        for b in range(L.nb):
            w=L.dp(b).weight.detach().flatten()
            for j in (saved[b].float()!=w).nonzero().flatten().tolist():
                prior=float(saved[b][j])
                keys.append(S.make_entry(L,b,j,prior,float(w[j])-prior))
        return keys
    def replay(stack,parts):
        for part in parts:
            train.check_patch(L,part,doc['policy'],False)
            stack.enter_context(S.preview(L,part))
            train.check_patch(L,part,doc['policy'],True)
    evidence=dict(parent_sha256=doc['parent_sha256'],record_sha256=train.digest(doc),audits=[])
    def ask(label):
        start=time.perf_counter()
        got=solo(L,exam)
        evidence['audits'].append(dict(condition=label,seconds=time.perf_counter()-start,
            matched=sum(s['right'] for s in got),answers=got))
        print(label,evidence['audits'][-1]['matched'],flush=True)
        return got
    require(not diff(),'Unexpected off-grid starting weights')
    with ExitStack() as stack:
        replay(stack,doc['prior_chain'])
        with ExitStack() as held:
            replay(held,[g['patch'] for g in doc['groups']])
            evidence['net']=diff()
            key=lambda p:(p['b'],p['index'])
            require(sorted(doc['net_patch'],key=key)==evidence['net'],'Weight ledger mismatch')
            evidence['practice']=solo(L,practice)
            result=ask('after reinforcement')
            evidence['differences']=differences(evidence['practice'],doc['final'])+differences(result,doc['audit'])
        ask('before reinforcement')
    require(not diff(),'Parent restoration failed')
    ask('stock')
    evidence['restored']=not diff()
    evidence['verified']=not evidence['differences'] and evidence['restored']
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:json.dump(evidence,f,indent=1)
    require(evidence['verified'],'Inspect cold differences')

if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
