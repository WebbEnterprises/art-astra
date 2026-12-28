"""CPU exam with mixed-length masked prompt batches. No answer enters inference."""
import run,torch,bench,pilot,time,sys,json
from pathlib import Path
from contextlib import contextmanager

@contextmanager
def workers(n):
    old=torch.get_num_threads()
    if n<=0:raise ValueError('positive worker count required')
    try:
        torch.set_num_threads(n)
        yield
    finally:
        torch.set_num_threads(old)


def serial(L,questions):
    return [L.reply(q) for q in questions]


@torch.no_grad()
def decode(L,questions,batch=12,threshold=.02,stats=None):
    """Greedy prefill with left padding and native causal masks and offsets.
    A numerically close race anywhere, including stop, triggers a fresh solo decode.
    Replace exhausted members by masking their outputs. No state crosses batches."""
    if batch<1 or batch>32 or threshold<0:raise ValueError('batch 1..32 and nonnegative guard required')
    enc=[L.encode(q) for q in questions]
    order=sorted(range(len(enc)),key=lambda i:len(enc[i]))
    answers=[None]*len(enc)
    if stats is None:stats={}
    stats.update(batches=0,uncertain=[],changed_on_solo=[],padding=0)
    for i in range(0,len(enc),batch):
        ids=order[i:i+batch]
        if len(ids)==1:
            answers[ids[0]]=L.reply(questions[ids[0]]);continue
        stats['batches']+=1
        n=len(ids);width=max(len(enc[k]) for k in ids)
        pad=int(L.tok.pad_token_id if L.tok.pad_token_id is not None else L.stop_tok)
        x=torch.full((n,width),pad,dtype=torch.long)
        mask=torch.zeros_like(x)
        for j,k in enumerate(ids):
            x[j,-len(enc[k]):]=torch.tensor(enc[k])
            mask[j,-len(enc[k]):]=1
        stats['padding']+=int((mask==0).sum())
        past=None;done=[False]*n;tokens=[[]for _ in ids];weak=[False]*n
        for step in range(L.maxnew):
            pos=(mask.cumsum(1)-1).clamp(min=0)
            o=L.dec(input_ids=x,attention_mask=mask,position_ids=pos[:,-x.shape[1]:],
                    use_cache=True,past_key_values=past)
            past=o.past_key_values
            if past is None:raise RuntimeError('KV cache unavailable')
            logits=L.logits_of(o.last_hidden_state[:,-1])
            score,ix=logits.topk(2,dim=-1)
            margin=score[:,0]-score[:,1]
            for j,t in enumerate(ix[:,0].tolist()):
                if done[j]:continue
                if not torch.isfinite(margin[j]) or margin[j]<threshold:weak[j]=True
                if t in L.stops:done[j]=True
                else:tokens[j].append(t)
            if all(done):break
            x=ix[:,:1]
            mask=torch.cat([mask,torch.ones_like(x)],1)
        del past,o
        for j,k in enumerate(ids):
            a=dict(text=L.tok.decode(tokens[j]),tokens=tokens[j],stop=done[j])
            if weak[j] or not done[j]:
                stats['uncertain'].append(k)
                z=L.reply(questions[k])
                if a!=z:stats['changed_on_solo'].append(k)
                a=z
            answers[k]=a
    return answers


def main(model,out):
    L=bench.load(model);pilot.spill(L)
    public=json.load(open(bench.CH+'../../assets/everyday.json'))
    qs=[x['q'] for x in public[:8]]+[q for g in json.load(open('rounds.json'))['groups'] for q in g['questions']]
    qs.extend(x['q'] for x in json.load(open('rounds.json'))['audit'])
    doc=dict(prompts=qs,runs=[])
    L.reply(qs[0])
    for n,b in [(4,0),(4,14),(2,14),(8,14),(1,14),(4,7),(4,14),(4,0)]:
        t0=time.perf_counter();how={}
        with workers(n):
            t=time.perf_counter()
            r=serial(L,qs) if not b else decode(L,qs,b,stats=how)
            elapsed=time.perf_counter()-t
        if 'ref' not in doc:doc['ref']=r
        diff=[dict(i=i,reply=v) for i,v in enumerate(r) if v!=doc['ref'][i]]
        run=dict(threads=n,batch=b,seconds=elapsed,diff=diff,stats=how)
        doc['runs'].append(run)
        print(run,flush=True);bench.save(out,doc)

if __name__=='__main__':main(*sys.argv[1:])
