/* Token history for recorded examples and authenticated Astra runs.
   Queries are submitted explicitly. A recorded example never calls the server. */
(() => {
  'use strict';
  const pageSize=12;
  const fold=s=>String(s??'').normalize('NFKC').toLowerCase().trim();
  const words=s=>new Set(fold(s).match(/[\p{L}\p{N}]+/gu)||[]);
  const spanBounds=(s,side)=>side==='before'?[s.i,s.j]:[s.k,s.l];
  function interval(t,s,side){
    const [a,b]=spanBounds(s,side),pieces=t[side+'_pieces'];
    const start=pieces.slice(0,a).join('').length;
    return [start,start+pieces.slice(a,b).join('').length];
  }
  // A word may start before or end after the subword pieces that changed.
  function range(t,s,side){
    const [a,b]=interval(t,s,side),raw=t[side],other=side==='before'?'after':'before';
    const [i,j]=interval(t,s,other),diff=t[other].slice(i,j);
    let start=a,end=b;
    for(const m of raw.matchAll(/[\p{L}\p{N}\p{M}]+(?:['’][\p{L}\p{N}\p{M}]+)*/gu)){
      const x=m.index,y=x+m[0].length;
      const beforeSuffix=a===b&&y===a&&/^[\p{L}\p{N}\p{M}]/u.test(diff);
      const afterPrefix=a===b&&x===b&&/[\p{L}\p{N}\p{M}]$/u.test(diff);
      if((x<b&&a<y)||beforeSuffix||afterPrefix){start=Math.min(start,x);end=Math.max(end,y)}
    }
    return [start,end];
  }
  function matches(t,s,side,filter){
    if(!filter)return true;
    const [start,end]=spanBounds(s,side);
    if(/^#\d+$/.test(filter))return t[side+'_ids'].slice(start,end).includes(Number(filter.slice(1)));
    const [a,b]=range(t,s,side);
    return fold(t[side].slice(a,b)).includes(filter);
  }
  function lookup(items,q={}){
    const a=fold(q.before),b=fold(q.after),context=words(q.context);
    const from=Math.max(0,Number(q.offset)||0),rows=[];
    for(const t of items){
      if(t.accepted===false||t.patch?.length!==1||!Array.isArray(t.spans))continue;
      const matched=t.spans.findIndex(s=>matches(t,s,'before',a)&&matches(t,s,'after',b));
      if(matched<0&&(a||b))continue;
      const tokens=words([t.q,t.before,t.after].join(' '));
      const overlap=[...context].filter(x=>tokens.has(x)).length;
      if(context.size&&!overlap)continue;
      rows.push({...t,matched,overlap});
    }
    rows.sort((x,y)=>y.overlap-x.overlap||(y.at||0)-(x.at||0));
    const end=from+pageSize;
    return {total:rows.length,results:rows.slice(from,end),next:end<rows.length?end:null,
            model:items[0]?.model||''};
  }

  function el(tag,cls,...children){
    const node=document.createElement(tag);
    node.className=cls;
    node.append(...children);
    return node;
  }
  const box=(cls,...children)=>el('div',cls,...children);
  const text=(cls,s)=>el('span',cls,String(s));
  const hint=s=>el('small','tm-hint',s);
  function button(cls,s,fn){
    const node=el('button',cls,s);
    node.type='button';
    node.addEventListener('click',fn);
    return node;
  }
  function icon(){
    const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');
    svg.setAttribute('viewBox','0 0 36 36');
    svg.setAttribute('aria-hidden','true');
    for(const [d,color] of [
      ['M5 4H20Q23 4 23 7V13Q23 16 20 16H5Q2 16 2 13V7Q2 4 5 4Z','#ff9a79'],
      ['M16 20H31Q34 20 34 23V29Q34 32 31 32H16Q13 32 13 29V23Q13 20 16 20Z','#c8bcf7'],
      ['M8 8V12M12 8V12M16 8V12M20 24V28M24 24V28M28 24V28','none'],
      ['M4 21V23Q4 26 7 26H9M7 23L10 26L7 29M32 15V13Q32 10 29 10H27M29 7L26 10L29 13','none']
    ]){
      const path=document.createElementNS(ns,'path');
      for(const [key,value] of Object.entries({d,fill:color,stroke:svg.childNodes.length===3?'currentColor':'#302334','stroke-width':1.65,'stroke-linecap':'round','stroke-linejoin':'round'}))path.setAttribute(key,value);
      svg.append(path);
    }
    return svg;
  }
  function abbreviation(t,s,side){
    const [a,b]=range(t,s,side);
    const recorded=t.changes?.[t.spans.indexOf(s)]?.[side]?.word;
    return (a!==b&&recorded)||t[side].slice(a,b).trim()||(a===b?(side==='before'?'Insertion':'Deletion'):'Spacing');
  }

  function changeOutput(t,side,focus,onWord){
    const raw=t[side],output=box('tm-output'),chips=box('tm-chips');
    const label=side==='before'?'Before':'After';
    const row=box('tm-result tm-'+side,box('tm-caption',text('tm-side',label)),output,chips);
    const ranges=[],seen=new Set();
    for(const [n,s] of t.spans.entries()){
      const [a,b]=range(t,s,side);
      if(a===b)continue;
      const last=ranges.at(-1);
      if(last&&last.b>=a){
        last.b=Math.max(last.b,b);
        last.active=last.active||n===focus;
      }else ranges.push({a,b,active:n===focus});
    }
    let pos=0;
    for(const {a,b,active} of ranges){
      const phrase=raw.slice(a,b);
      output.append(raw.slice(pos,a),el('mark',active?'tm-match':'',phrase));
      pos=b;
      const pieces=phrase.match(/[\p{L}\p{N}\p{M}]+(?:['’][\p{L}\p{N}\p{M}]+)*/gu)||[phrase.trim()];
      for(const word of pieces){
        if(!word||seen.has(word)||word.length>96)continue;
        seen.add(word);
        const chip=button('tm-chip',word,()=>onWord(side,word));
        chip.setAttribute('aria-label','Use “'+word+'” in the '+label.toLowerCase()+' search');
        chips.append(chip);
      }
    }
    output.append(raw.slice(pos));
    if(!raw)output.append('Empty output');
    if(!ranges.length)chips.append(hint(!t.spans.length?(t.before_stop===t.after_stop?'Same tokens':'Stop decision changed'):side==='before'?'Inserted in the new reply':'Removed from the earlier reply'));
    return row;
  }
  function technical(t,side){
    const label=side==='before'?'Before':'After',ids=t[side+'_ids'],parts=t[side+'_pieces'];
    const changed=new Set();
    for(const s of t.spans){
      const [a,b]=spanBounds(s,side);
      for(let i=a;i<b;i++)changed.add(i);
    }
    const line=box('tm-fact',text('',label),el('code','',ids.length+' tokens · '+(t[side+'_stop']===false?'No stop':t[side+'_stop']===true?'Stopped':'Stop unknown')));
    const info=box('',line);
    const tokens=el('details','tm-stream',el('summary','',label+' · All generated tokens'));
    for(const i of changed){
      const glyph=parts[i].replaceAll(' ','␣').replaceAll('\n','↵').replaceAll('\t','⇥')||'∅';
      info.append(box('tm-fact',text('','Position '+(i+1)),el('code','',glyph+' · ID '+ids[i])));
    }
    if(ids.length){
      tokens.addEventListener('toggle',()=>{
        if(!tokens.open||tokens.childElementCount>1)return;
        for(let i=0;i<ids.length;i++){
          tokens.append(box('tm-fact',text('','Position '+(i+1)),el('code','',JSON.stringify(parts[i])+' · ID '+ids[i])));
        }
      });
      info.append(tokens);
    }
    return info;
  }
  function attachStreams(meta,t){
    meta.addEventListener('toggle',()=>{
      if(!meta.open||meta.querySelector('.tm-token-detail'))return;
      meta.append(box('tm-token-detail',hint('Positions start at 1. ␣ marks a space and ∅ marks a split character. Expand the complete output for exact pieces.'),
        technical(t,'before'),technical(t,'after')));
    });
  }
  const origin=(t,demo)=>demo?'Recorded example':t.source==='submitted'?'Agent submission':t.source==='native'?'Astra trainer':'Source unspecified';
  function mount(container,{query,onPick,demo=false,allOnly=false,recorded=demo}){
    const root=el('section','tm-map');
    root.setAttribute('aria-label',recorded?'Recorded word change history':'Word change history');
    const title=el('h3','tm-title','Word change history');
    const source=text('tm-source',demo?'Recorded example':allOnly?'All models · Single-weight edits':'Single-weight edits');
    const form=el('form','tm-search'),fields={};
    const makeField=(key,label,placeholder,length)=>{
      const input=el('input','');
      input.type='text';input.maxLength=length;input.placeholder=placeholder;
      input.spellcheck=false;input.autocomplete='off';input.autocapitalize='none';
      fields[key]=input;
      return el('label','tm-field tm-'+key,text('',label),input);
    };
    const before=makeField('before','Before word',demo?'Jejunum':'Earlier word',96);
    const after=makeField('after','After word',demo?'Duodenum':'New word',96);
    const context=makeField('context','Context (optional)','Words in the question or reply',240);
    const scope=el('select','');
    for(const [key,label] of [['run','This run'],['model','This model'],['all','All models']]){
      scope.add(new Option(label,key,key===(demo?'run':'all'),key===(demo?'run':'all')));
    }
    const submit=el('button','tm-primary','Search changes');
    submit.type='submit';
    const clear=button('tm-clear','Clear filters',()=>{reset();fields.before.focus()});
    clear.hidden=true;
    if(demo||allOnly)form.classList.add('tm-demo');
    form.append(before,text('tm-arrow','→'),after,context);
    if(!demo&&!allOnly)form.append(el('label','tm-field tm-scope',text('','Search in'),scope));
    form.append(submit);
    form.autocomplete='off';
    const message=box('tm-status'),nav=box('tm-nav');
    message.setAttribute('role','status');
    const list=box('tm-list'),detail=box('tm-detail'),chart=box('tm-chart',list,detail);
    list.setAttribute('role','group');list.setAttribute('aria-label','Matching edits');
    chart.hidden=true;
    const tip=hint('Enter one word or both sides of a change. Add context to find similar wording. Leave the fields blank for recent edits.');
    root.append(box('tm-top',box('tm-name',icon(),title),source),form,box('tm-foot',tip,clear),
      box('tm-meta',message,nav),chart);
    container.append(root);

    let sequence=0,previous=[],current=null;
    function clearResults(){
      message.textContent='';nav.replaceChildren();list.replaceChildren();detail.replaceChildren();chart.hidden=true;
    }
    function reset(){
      ++sequence;previous=[];current=null;
      submit.disabled=false;form.reset();clear.hidden=true;clearResults();
      if(demo)return search();
    }
    function onWord(side,word){
      fields[side].value=word;edited();fields[side].focus();
    }
    function select(t,node){
      for(const choice of list.children)choice.setAttribute('aria-pressed',String(choice===node));
      const p=t.patch[0];
      const grade=({pass:'Accepted',miss:'Missed',pending:'Review pending'})[t.grade]||'Review pending';
      const question=el('h4','tm-question',t.q||'No question recorded');
      const where=[origin(t,recorded),t.producer,t.chapter!=null?'Chapter '+t.chapter:'',t.round!=null?'Round '+t.round:'',
        t.role==='retention'?'Protected reply':t.role==='fresh'?'Fresh wording':'Target reply'].filter(Boolean).join(' · ');
      const header=box('tm-line',hint(where),text('tm-grade tm-'+(t.grade==='pass'?'pass':t.grade==='miss'?'miss':'pending'),grade));
      const sides=box('tm-pair',changeOutput(t,'before',t.matched??0,onWord),changeOutput(t,'after',t.matched??0,onWord));
      const help=hint('Select a changed word to put it in the search above.');
      const coords='Block '+p.b+' · Row '+p.row+' · Column '+p.col;
      const pos=box('tm-address',el('strong','',coords),el('code','',String(p.before)+' → '+String(p.value)));
      const whereTo=box('tm-location',pos);
      if(onPick){
        const locate=button('tm-locate','View on map ↗',()=>onPick(t));
        locate.title=coords;
        whereTo.append(locate);
      }
      const stamp=t.at?new Date(t.at*1000).toLocaleString():'';
      const meta=el('details','tm-info',el('summary','','Token details · '+String(t.model||'Model details')+(t.version?' · '+t.version:'')));
      const tokenDigest=typeof t.tokenizer==='string'?t.tokenizer:t.tokenizer?.digest||t.tokenizer?.sha256;
      attachStreams(meta,t);
      for(const [key,value] of [['Edit',t.edit_id],['Observation',t.event_id],['Run',t.run],['Architecture',t.architecture],['Before state',t.revision_before],['After state',t.revision_after],['Checkpoint',t.checkpoint],['Digest',t.checkpoint_digest||t.checkpoint_sha256],['Tensor',t.tensor],['Tokenizer',tokenDigest],['Observed',stamp],['Flat index',p.index]]){
        if(value!==undefined&&value!==null&&value!=='')meta.append(box('tm-fact',text('',key),el('code','',String(value))));
      }
      const review=box('tm-review');
      const verdict=t.review?.verdict,note=t.review?.note;
      if(verdict||note||t.source==='submitted'){
        review.append(el('strong','',t.source==='submitted'?'Agent review':'Review'),text('',' · '+String(verdict||'No verdict recorded')));
        if(note)review.append(box('',hint(String(note))));
      }else review.hidden=true;
      detail.replaceChildren(header,question,sides,help,review,whereTo,meta,
        hint('This comparison links a reply change to one observed weight edit. Verify the site and earlier answers again before reuse.'));
    }
    function show(doc,q){
      const items=doc.results||[],start=q.offset;
      clearResults();
      const textModel=q.scope==='model'&&doc.model?' · '+doc.model:'';
      if(!items.length){
        message.textContent=(q.before||q.after||q.context?'No matching word changes. Try fewer filters.':'No recorded single-weight word changes in this selection.')+textModel;
      }else{
        message.textContent=(start||doc.next!=null?(start+1)+'–'+(start+items.length)+' of ':'')+doc.total+
          (doc.total===1?' matching reply':' matching replies')+textModel;
      }
      for(const item of items){
        const p=item.patch[0],s=item.spans[item.matched]||item.spans[0];
        const a=s?abbreviation(item,s,'before'):'Same tokens',b=s?abbreviation(item,s,'after'):item.before_stop!==item.after_stop?'Stop changed':'Reply held';
        const line=box('tm-transition',text('tm-from',a),text('tm-forward','→'),text('tm-to',b));
        const node=button('tm-choice',line,()=>select(item,node));
        node.append(hint('B'+p.b+' · R'+p.row+' · C'+p.col),text('tm-preview',item.q||item.model||''));
        if(q.scope!=='run')node.append(text('tm-preview',[origin(item,recorded),item.model,item.version||item.run].filter(Boolean).join(' · ')));
        list.append(node);
      }
      if(items.length){chart.hidden=false;select(items[0],list.firstChild);list.scrollTop=0}
      if(previous.length)nav.append(button('tm-page','Previous',()=>search(previous.at(-1),previous.slice(0,-1))));
      if(doc.next!=null)nav.append(button('tm-page','Next',()=>search(doc.next,[...previous,start])));
    }
    async function search(offset=0,history=[]){
      const ticket=++sequence;
      const q={before:fields.before.value.trim(),after:fields.after.value.trim(),
        context:fields.context.value.trim(),scope:scope.value,offset};
      current=q;previous=history;clearResults();
      submit.disabled=true;clear.hidden=false;message.textContent='Searching recorded token changes…';
      try{
        const doc=await query(q);
        if(ticket===sequence)show(doc,q);
      }catch(err){
        if(ticket===sequence)message.textContent=err?.message||'Token search unavailable. Try again.';
      }finally{
        if(ticket===sequence)submit.disabled=false;
      }
    }
    function edited(){
      ++sequence;submit.disabled=false;clear.hidden=false;
      if(current){nav.replaceChildren();message.textContent='Search again to apply the new filters.'}
    }
    form.addEventListener('input',edited);
    form.addEventListener('submit',event=>{event.preventDefault();search()});
    if(demo)search();
    return {root,search,reset,refresh:()=>{if(current)return search()}};
  }
  const verdict=t=>['improved','equivalent','regressed'].includes(t.review?.verdict)?t.review.verdict:'pending';
  const coordKey=t=>t.coordinate_id||JSON.stringify([t.architecture||t.model,t.tensor,t.total,t.rows,t.cols,t.patch[0].b,t.patch[0].row,t.patch[0].col]);
  const editKey=t=>t.edit_key||JSON.stringify([t.run,t.checkpoint,t.edit_id||t.event_id||t.id]);
  function localHistory(items,q){
    const context=words(q.context);
    const all=items.filter(t=>{
      if(t.accepted===false||t.patch?.length!==1)return false;
      const p=t.patch[0];
      if(!['b','row','col'].every(k=>p[k]===q[k]))return false;
      if(q.word&&![t.before,t.after].some(v=>fold(v).includes(fold(q.word))))return false;
      if(context.size&&![...words([t.q,t.before,t.after].join(' '))].some(w=>context.has(w)))return false;
      if(q.checkpoint_prefix&&!fold(t.checkpoint).startsWith(fold(q.checkpoint_prefix)))return false;
      if(q.version&&t.version!==q.version)return false;
      if(q.direction&&q.direction!==(p.delta>0?'increase':'decrease'))return false;
      return !q.outcome||q.outcome===verdict(t);
    });
    all.sort((a,b)=>coordKey(a).localeCompare(coordKey(b))||String(a.checkpoint).localeCompare(String(b.checkpoint))
      ||(b.at||0)-(a.at||0)||editKey(a).localeCompare(editKey(b)));
    const i=q.offset||0,j=i+pageSize;
    return {total:all.length,results:all.slice(i,j),next:j<all.length?j:null,
      edits:new Set(all.map(editKey)).size,coordinates:new Set(all.map(coordKey)).size};
  }
  function history(container,{query,source='All models',example=false}){
    const root=el('section','tm-map tm-history');
    root.setAttribute('aria-label','Coordinate history');
    const site=el('h3','tm-title','Coordinate history'),pointLabel=el('strong','th-site');
    site.tabIndex=-1;
    const closeButton=button('tm-page','Close history',close);
    const intro=hint(example&&source==='Recorded practice · Two runs'?
      'Both strategies used the same starting checkpoint and questions. Compare the two recorded edits below. IDs and RAM steps come from the saved reports. These examples are separate from live counts.':
      'Review single-weight observations. The same indices can refer to different tensors. Repeated effects are evidence about these questions and model states only.');
    const form=el('form','th-form'),fields={};
    form.autocomplete='off';
    function field(key,name,spec,n){
      const input=el(Array.isArray(spec)?'select':'input','');
      if(Array.isArray(spec)){
        input.add(new Option('All',''));
        for(const val of spec)input.add(new Option(val[0].toUpperCase()+val.slice(1),val));
      }else{
        input.type='text';input.maxLength=n;input.placeholder=spec;input.spellcheck=false;
        input.autocomplete='off';input.autocapitalize='off';
      }
      fields[key]=input;
      form.append(el('label','tm-field',text('',name),input));
    }
    field('word','Word','Either reply',160);
    field('context','Context','Prompt or reply',240);
    field('checkpoint_prefix','Checkpoint','First 4+ characters',64);
    fields.checkpoint_prefix.pattern='[0-9A-Fa-f]{4,64}';
    fields.checkpoint_prefix.title='First 4–64 characters of a checkpoint hash';
    field('version','Trainer version','Exact version',160);
    field('direction','Direction',['increase','decrease']);
    field('outcome','Meaning',['improved','equivalent','regressed','pending']);
    const apply=el('button','tm-primary','Filter history');
    apply.type='submit';
    const clear=button('tm-clear','Reset filters',()=>{form.reset();search()});
    form.append(box('th-controls',apply,clear));
    const status=box('tm-status'),nav=box('tm-nav'),list=box('th-results');
    status.setAttribute('role','status');
    root.append(box('tm-top',box('tm-name',icon(),site),closeButton),
       box('tm-line',pointLabel,text('tm-source',source)),intro,form,box('tm-meta',status,nav),list);
    container.append(root);
    root.hidden=true;
    let current,sequence=0,stack=[];
    function close(){current=null;++sequence;root.hidden=true;list.replaceChildren();nav.replaceChildren()}
    function open(p){
      current={b:p.b,row:p.row,col:p.col};
      pointLabel.textContent='Block '+p.b+' · Row '+p.row+' · Column '+p.col;
      root.hidden=false;form.reset();
      search();site.focus({preventScroll:true});root.scrollIntoView({block:'start'});
    }
    function editField(key,value){
      fields[key].value=value;
      fields[key].focus();
      fields[key].dispatchEvent(new Event('input',{bubbles:true}));
    }
    const unknown='Not recorded';
    const fact=(k,v)=>box('tm-fact',text('',k),el('code','',v==null||v===''?unknown:String(v)));
    const count=(n,noun)=>n+' '+noun+(n===1?'':'s');
    function observation(t){
      const role=({target:'Target',retention:'Protected answer',fresh:'Fresh wording'})[t.role]||'Reply';
      const outcome=verdict(t);
      const grade=({pass:'Passed',miss:'Missed',pending:'Awaiting grade'})[t.grade]||'Ungraded';
      const badge=text('tm-grade tm-'+(outcome==='regressed'?'miss':outcome==='improved'?'pass':outcome),
        outcome[0].toUpperCase()+outcome.slice(1));
      const onWord=(_,word)=>editField('word',word);
      const row=box('th-observation',box('tm-line',hint([role,grade,t.chapter!=null?'Chapter '+t.chapter:'',
        t.round!=null?'Round '+t.round:''].filter(Boolean).join(' · ')),badge),el('h4','tm-question',t.q),
        box('tm-pair',changeOutput(t,'before',t.matched??0,onWord),changeOutput(t,'after',t.matched??0,onWord)),
        hint(t.review?.note||'No review reason recorded.'));
      const info=el('details','tm-info',el('summary','','Token details and observation ID'));
      info.append(fact('Observation',t.event_id||t.id),fact('Tokenizer',t.tokenizer));
      attachStreams(info,t);
      row.append(info);
      return row;
    }
    function show(doc,q){
      const groups=new Map();
      for(const row of doc.results){
        const key=JSON.stringify([coordKey(row),row.checkpoint,row.tokenizer]);
        if(!groups.has(key))groups.set(key,{first:row,edits:new Map()});
        const edits=groups.get(key).edits;
        const id=editKey(row);
        if(!edits.has(id))edits.set(id,[]);
        edits.get(id).push(row);
      }
      const paged=q.offset>0||doc.next!=null;
      const stats=[count(doc.edits,'edit'),count(doc.total,'observation'),count(doc.coordinates,'tensor location')];
      if(doc.unlinked)stats.push(count(doc.unlinked,'unlinked observation'));
      if(paged)stats.push('Showing '+(q.offset+1)+'–'+(q.offset+doc.results.length)+' · edits may span pages');
      status.textContent=doc.total?stats.join(' · '):'No recorded single-weight observations at this coordinate with these filters.';
      for(const {first:t,edits} of groups.values()){
        const group=el('article','th-group');
        const badge=text('th-hash',t.checkpoint?'Checkpoint '+t.checkpoint.slice(0,12):'Checkpoint unavailable');
        group.append(box('tm-line',el('strong','th-model',t.model||'Unknown model'),badge),
          el('code','th-tensor',[t.architecture||'Architecture unavailable',t.canonical_tensor||t.tensor||'Tensor unavailable',
            t.total+' blocks',t.rows+' × '+t.cols].join(' · ')));
        const full=el('details','tm-info',el('summary','','Full checkpoint and tokenizer'),
          fact('Checkpoint',t.checkpoint),fact('Tokenizer',t.tokenizer),fact('Flat index',t.patch[0].index));
        if(t.checkpoint)full.append(button('tm-page','Use this checkpoint',()=>{fields.checkpoint_prefix.value=t.checkpoint;search()}));
        group.append(full);
        for(const observations of edits.values()){
          const e=observations[0],p=e.patch[0];
          const tally=e.observation_count>observations.length?observations.length+' of '+count(e.observation_count,'observation')+' shown':
            count(observations.length,'observation')+(paged?' on this page':'');
          const accepted=e.accepted===true?'Accepted':e.accepted===false?'Unaccepted':'Acceptance unrecorded';
          const stamp=e.at?new Date(e.at*1000).toLocaleString():'Time unavailable';
          const decision=box('th-edit',box('tm-line',el('b','',e.version||'Version unavailable'),hint(stamp)),
            hint([origin(e,example),e.producer,e.model,e.run,accepted].filter(Boolean).join(' · ')),
            box('th-values',el('code','',p.before+' → '+p.value),text('th-delta','Δ '+(p.delta>0?'+':'')+p.delta),
              text('th-type',e.dtype==='bfloat16'?'BF16':e.dtype||'Precision unavailable')),
            hint([tally,
              e.protected_unchanged!=null?e.protected_unchanged+' protected replies unchanged':'Unchanged count unavailable'].join(' · ')));
          if(e.legacy)decision.append(hint('Legacy entry. An earlier trainer may not have recorded shared edit IDs or exact revisions.'));
          const evidence=el('details','tm-info',el('summary','','Edit ID and model revisions'),
            fact('Edit ID',e.edit_id),fact('Trainer',e.version),fact('Recorded tensor',e.tensor),fact('Before',e.revision_before),fact('After',e.revision_after),fact('Next save',e.saved_after),
            fact('Time (UTC)',e.at?new Date(e.at*1000).toISOString():null));
          if(e.version)evidence.append(button('tm-page','Use this version',()=>{fields.version.value=e.version;search()}));
          decision.append(evidence,...observations.map(observation));
          group.append(decision);
        }
        list.append(group);
      }
      function page(offset,traces){search(offset,traces);root.scrollIntoView({block:'start'})}
      if(stack.length)nav.append(button('tm-page','Previous',()=>page(stack.at(-1),stack.slice(0,-1))));
      if(doc.next!=null)nav.append(button('tm-page','Next',()=>page(doc.next,[...stack,q.offset])));
    }
    async function search(offset=0,previous=[]){
      if(!current)return;
      const ticket=++sequence,q={...current,offset};
      for(const [key,field] of Object.entries(fields))if(field.value.trim())q[key]=field.value.trim();
      apply.disabled=true;stack=previous;nav.replaceChildren();list.replaceChildren();
      status.textContent='Loading observations…';
      try{
        const doc=await query(q);
        if(ticket===sequence)show(doc,q);
      }catch(err){
        if(ticket===sequence)status.textContent=err?.message||'History unavailable. Try again.';
      }finally{if(ticket===sequence)apply.disabled=false}
    }
    form.addEventListener('input',()=>{++sequence;apply.disabled=false;nav.replaceChildren();status.textContent='Apply filters to refresh the results.'});
    form.addEventListener('submit',event=>{event.preventDefault();search()});
    return {open,close,root};
  }
  async function queryHistory(q){
    const response=await fetch(document.body.dataset.base+'/api/art-astra/tokens',{method:'POST',credentials:'same-origin',cache:'no-store',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({...q,scope:'all'})});
    if(!response.ok)throw Error(response.status===400?'Check the filters, then try again.':'History unavailable. Check your sign-in and retry.');
    return response.json();
  }
  window.AstraTokenMap={mount,lookup,history,queryHistory,localHistory};
})();
