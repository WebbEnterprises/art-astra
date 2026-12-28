"""Continue the completed duodenum demo on a fresh local model. Keep all changes in RAM.
python -B graduate.py ../model examples/lesson.json results/lesson.json results/graduate.json
The first unassisted follow-up advances the queue if correct. Otherwise repair
that wording and require three fresh consecutive successes, resetting on every miss.
"""
import argparse,json,time
from datetime import datetime,timezone
from pathlib import Path
from train import require, digest, fingerprint, limits, check_patch
import classroom as C

def utc():
    return datetime.now(timezone.utc).isoformat()

# Fixed closed-name questions. Replacements are committed to the log before inference.
RETIRED={
'What part of the gut gets bile and pancreatic juice first?':[
 'Which small bowel section first receives both bile and pancreatic juice?',
 'The pancreatic duct and bile duct empty into which intestinal section?',
 'Where in the small intestine do pancreatic juice and bile enter?',
 'What first intestinal segment receives digestive juices from the pancreas?'],
'Which part of the intestine comes before the jejunum?':[
 'Which section of the small intestine leads directly into the jejunum?',
 'What is the small bowel segment between the stomach and jejunum?',
 'Which intestinal segment ends where the jejunum begins?',
 'What part of the small bowel comes immediately before the jejunum?'],
'After passing through the pylorus, food enters which section?':[
 'Which intestinal section comes right after the pylorus?',
 'Which part of the small bowel receives food at the stomach exit?',
 'What small intestine segment begins at the pyloric valve?',
 'Which intestinal section lies just beyond the stomach outlet?'],
'Where in the small intestine does bile first mix with food?':[
 'In which intestinal section does bile first meet stomach contents?',
 'Where in the small bowel does bile first mix with a meal?',
 'What first section of the small intestine mixes food with bile?',
 'Bile joins partially digested food in which first intestinal segment?']}
# Three roles for the updated protocol. The question direction is reversed
# for the first prompt. The other two use a concrete explanation and a
# neighboring concept. Fallback wording stays disjoint from the first audit.
FLIPS=[
 ('Which organ makes pancreatic juice that enters the duodenum?', 'Pancreas'),
 ('Which small intestine segment immediately follows the duodenum?', 'Jejunum'),
 ('Which organ sends food through the pylorus into the duodenum?', 'Stomach'),
 ('What fluid from the liver mixes with food in the duodenum?', 'Bile')]
CONNECTIONS=[
 'Pancreatic enzymes travel down a duct. Which intestinal segment receives them first?',
 'Food passes through the first intestinal segment before reaching the jejunum. Name that segment.',
 'The stomach releases food through a muscular ring. Which intestinal section receives it?',
 'Bile helps digest fats. In which intestinal section does this first happen?']
NEW=[
 'What is the C-shaped first part of the small intestine?',
 'Which segment of the small bowel begins at the stomach outlet?',
 'Which first intestinal segment receives secretions from the pancreas?',
 'Which small bowel section directly precedes the jejunum?',
 'What section of small intestine curves around the pancreatic head?',
 'The pyloric sphincter separates the stomach from which intestinal segment?',
 'Which part of the small bowel contains the major duodenal papilla?',
 'Which intestinal section takes in bile just after food leaves the stomach?']

ADAPTIVE_AUDIT=[
 'Where does the common bile duct open in the small bowel?',
 'Which portion of small intestine lies between the pylorus and jejunum?',
 'Which C-shaped intestinal segment receives pancreatic secretions?',
 'Which small bowel segment follows the stomach in food digestion?',
 'Which section of intestine ends at the start of the jejunum?',
 'What is the first section that chyme reaches in the small bowel?',
 'What intestinal segment joins the stomach to the jejunum?',
 'Where does the pancreatic duct enter the small intestine?']

def build(raw,prior,legacy_two=False):
    guards,concepts,audit=C.parse(raw)
    require(len(prior['final'])==14 and all(z['right'] for z in prior['final']),'Expected the completed 14-row demo')
    bank={r['q']:r for r in guards+[x for c in concepts for k in ('questions','practice','contrast') for x in c[k]]}
    keep=[bank[r['q']] for r in prior['final']]
    require(len(set(r['q'] for r in keep))==14 and all(a['term']==b['term'] for a,b in zip(keep,prior['final'])),'Prior roster mismatch')
    require(all(a['q']==b['q'] and a['term']==b['term'] for a,b in zip(audit,prior['audit'],strict=True)),'Prior audit mismatch')
    misses=[r for r in prior['audit'] if not r['right']]
    require({r['q'] for r in misses}==set(RETIRED),'Expected four retired audit misses')
    reserved=NEW if legacy_two else ADAPTIVE_AUDIT
    extend=dict(protect=[dict(q=x['q'],answer=x['term']) for x in keep],
                concepts=[dict(name='Retired item '+str(i+1),answer=x['term'],questions=[x['q']],practice=RETIRED[x['q']])
                          for i,x in enumerate(misses)],audit=[dict(q=q,answer='Duodenum') for q in reserved])
    taken={C.normalize(q) for q in bank}|{C.normalize(x['q']) for x in audit}
    require(not taken.intersection(C.normalize(q) for q in reserved+sum(RETIRED.values(),[])),'Repeated wording')
    return extend

class Continuation(C.Classroom):
    def notify(self,phase,**kw):
        super().notify(phase,**kw)
        if time.perf_counter()>self.deadline:
            raise C.Review('Time budget reached during candidate preview')
    def repair(self,keys,kind):
        if time.perf_counter()>self.deadline:
            raise C.Review('Time budget reached before a new repair')
        # This demo has a closed key. Route unfamiliar responses to human review.
        for k in keys:
            r=self.current[k]
            if not r['right'] and (not r['stop'] or C.normalize(r['text']) not in
                {'stomach','jejunum','ileum','liver','gallbladder','pancreas','colon','pylorus','pancreatic duct'}):
                raise C.Review('Inspect an unfamiliar answer before editing: '+r['text'])
        return super().repair(keys,kind)

def reinforce(concepts):
    roles={}
    for c in concepts:
        i=list(RETIRED).index(c['questions'][0]['q'])
        q,t=FLIPS[i]
        fresh=[c['practice'][0],dict(q=q,term=t,forms=[t],rivals=[],cid='practice'),
               dict(c['practice'][0],q=CONNECTIONS[i]),c['practice'][1],
               c['practice'][2],c['practice'][3]]
        for r,kind in zip(fresh,['fresh','flipped','explanation','connection','alternative','alternative']):
            roles[r['q']]=kind
        c['practice']=fresh
    return roles

def main(model,lesson,prior_file,out,seconds,legacy_two):
    require(__debug__ and not out.exists() and out.suffix=='.json' and not out.is_symlink()
            and not out.resolve().is_relative_to(model.resolve()),'Choose an unused JSON output outside the model')
    start=time.perf_counter()
    prior=json.loads(prior_file.read_text())
    raw=json.loads(lesson.read_text())
    require(prior['status']=='practice_passed' and prior['lesson_sha256']==digest(raw),'Expected frozen completed lesson')
    lesson2=build(raw,prior,legacy_two)
    guards,concepts,audit=C.parse(lesson2)
    roles={} if legacy_two else reinforce(concepts)
    if roles:
        blocked={C.normalize(r['q']) for r in prior['final']+prior['audit']+audit}|{C.normalize(q) for q in NEW}
        require(len(roles)==24 and not {C.normalize(r) for r in roles} & blocked,'Duplicate alternate')
        # Materialize the actual queue and answers so the log reflects the exact plan.
        lesson2['concepts']=[dict(name=c['name'],questions=c['questions'],
             practice=[dict(row,kind=roles[row['q']]) for row in c['practice']]) for c in concepts]
    parent=fingerprint(model)
    require(prior['parent_sha256']==parent,'Parent mismatch')
    policy=prior['policy']
    limits(policy)
    doc=dict(format='astra-retired-demo-v1',started_utc=utc(),engine=C.astra.ENGINE,
             parent_sha256=parent,prior_sha256=digest(prior),lesson_sha256=digest(lesson2),
             lesson=lesson2,policy=policy,queue=[dict(q=c['questions'][0]['q'],wordings=[x['q'] for x in c['practice']],state='pending',streak=0) for c in concepts],
             next_audit_fingerprint=digest(lesson2['audit']),budget_seconds=seconds,
             batch=14,streak=2 if legacy_two else 3,adaptive=not legacy_two,roles=roles,reads=[],events=[],groups=[],before=[],final=[],audit=[],audit_correct=0,
             status='review',certified=False,published=False,prior_chain=[])
    out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        doc.update(updated_utc=utc(),seconds=time.perf_counter()-start)
        C.bench.save(str(out),doc)
    def emit(e):
        print(round(e['sec'],2),e['phase'],e['title'],e['detail'],flush=True)
        save()
    save()
    L=C.bench.load(str(model))
    require(L.store_dtype==C.torch.bfloat16,'Need BF16 parent')
    C.pilot.spill(L)
    s=Continuation(L,doc,emit,start)
    s.deadline=start+seconds
    for g in prior['groups']:
        p=g['patch']
        check_patch(L,p,policy,False)
        C.split.install(L,p)
        check_patch(L,p,policy,True)
        doc['prior_chain'].append(p)
        for v in p:s.original.setdefault((v['b'],v['index']),v)
    require(len(s.original)==prior['net_weights']==2,'Need original two changes')
    try:
        if not C.train.passed(s.present(guards)):
            raise C.Review('Prior 14 did not survive replay')
        retired=[c['questions'][0] for c in concepts]
        first=s.present(retired)
        for item,r in zip(doc['queue'],first):
            item.update(state='ready' if r['right'] else 'needs repair',initial=r['text'])
        # All four are now practice rows. Repair sequentially and retest every
        # previously correct answer. Check each row again when its turn arrives.
        for n,(item,c) in enumerate(zip(doc['queue'],concepts)):
            item['state']='repairing'
            save()
            q=item['q']
            if n and not legacy_two:
                # An earlier edit may have solved another waiting target.
                pending=[row for row in retired[n:] if not s.current[row['q']]['right']]
                for fresh in s.read(pending,'remaining retired questions'):
                    s.current[fresh['q']]=fresh
                    if fresh['right']:
                        s.event('proof','A later target carried without a direct edit',fresh['q'])
            item['before_turn']=s.current[q]['text']
            item['needed_edit']=not s.current[q]['right']
            if not s.current[q]['right']:
                s.repair([q],'retired')
            item['state']='reinforcing'
            item['observed']=[]
            s.streak=0
            for number,z in enumerate(c['practice']):
                if time.perf_counter()>s.deadline:raise C.Review('Time budget reached before next wording')
                r,=s.present([z])
                if number==0:
                    item['first_missed']=not r['right']
                    item['required']=2 if legacy_two else (3 if item['first_missed'] else 1)
                item['observed'].append(dict(q=z['q'],role=roles.get(z['q'],'alternative'),before=r['text'],unassisted=r['right']))
                item['streak']=s.streak
                save()
                if not r['right']:
                    s.repair([z['q']],'reinforcement')
                    # A taught wording earns no practice credit.
                    s.streak=0
                item['streak']=s.streak
                save()
                if s.streak>=item['required']:break
            if s.streak<item['required']:raise C.Review('More distinct practice wordings needed')
            item['state']='reinforced'
            save()
    except C.Review as ex:
        doc['reason']=str(ex)
        for step in doc['queue']:
            if step['state'] in ('repairing','reinforcing'):step['state']='review'
        s.event('review','Continuation paused',str(ex))
    doc['teaching_seconds']=time.perf_counter()-start
    s.finish(audit)
    doc['completed_utc']=utc()
    doc['total_touches']=doc['touches']+sum(map(len,doc['prior_chain']))
    save()
    print(doc['status'],doc['final_correct'],len(doc['final']),doc['audit_correct'],len(doc['audit']),flush=True)
    return 0 if doc['status']=='practice_passed' else 2

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','lesson','prior_file','out'):p.add_argument(key,type=Path)
    p.add_argument('--legacy-two',action='store_true',help='Replay the initial two-pass pilot only')
    p.add_argument('--seconds',type=int,default=245)
    raise SystemExit(main(**vars(p.parse_args())))
