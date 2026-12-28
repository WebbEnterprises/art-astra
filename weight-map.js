/* A point is an observed down-projection write or an explicitly labeled proposal.
   The three display axes have independent scales. No locations are inferred from counts. */
(() => {
  "use strict";
  const make=(tag,cls,...children)=>{
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    n.append(...children);
    return n;
  };
  const box=(cls,...kids)=>make('div',cls,...kids);
  const txt=(cls,t)=>make('span',cls,t);
  const btn=(label,fn,aria=label)=>{
    const b=make('button','',label);
    b.type='button';b.setAttribute('aria-label',aria);b.addEventListener('click',fn);return b;
  };
  const arrow=(t,fn,name)=>{const b=btn(t,fn,name);b.className='wm-arrow';return b};
  const vector=(tag,a={},...kids)=>{
    const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [k,v] of Object.entries(a))el.setAttribute(k,String(v));
    el.append(...kids);return el;
  };
  const pathOf=pts=>pts.map(([x,y])=>x.toFixed(2)+','+y.toFixed(2)).join(' ');
  const line=(pts,stroke,width=1,opacity=1,dash='none')=>vector('polyline',
    {points:pathOf(pts),fill:'none',stroke,'stroke-width':width,opacity,'stroke-dasharray':dash});
  const poly=(pts,fill,stroke,opacity,width=1)=>vector('polygon',
    {points:pathOf(pts),fill,'fill-opacity':opacity,stroke,'stroke-width':width});
  const word=(x,y,t,fill='#e0d9ff',size=14,anchor='middle')=>vector('text',
    {x,y,'text-anchor':anchor,fill,'font-size':size,'font-weight':550},String(t));
  const num=x=>x.toLocaleString('en-US');
  const coord=p=>'Block '+p.b+' · Row '+p.row+' · Column '+p.col;
  const clamp=(x,l,h)=>Math.min(h,Math.max(x,l));
  const ok=(n,len)=>Number.isSafeInteger(n)&&n>=0&&n<len;
  const dimensions=d=>[d.total,d.rows,d.cols].every(n=>Number.isSafeInteger(n)&&n>0);
  const inside=(p,d)=>p&&ok(p.b,d.total)&&ok(p.row,d.rows)&&ok(p.col,d.cols)&&
    (p.index==null||p.index===p.row*d.cols+p.col);
  const fraction=(u,n)=>n===1?.5:u/(n-1);
  const display=(n,delta=false)=>Number.isFinite(n)?(delta&&n>0?'+':'')+String(n):'—';
  const origin=.59;
  function mount(container,{onBlock=()=>{},onPoint=()=>{},history=null}={}){
    let d={},points=[],selected=-1,b=0,angle=origin,mode='stack',zoom=false,drag=null;
    const icon=vector('svg',{viewBox:'0 0 32 34','aria-hidden':true});
    for(let i=2;i>=0;i--)icon.append(poly([[2,9+7*i],[16,2+7*i],[30,9+7*i],[16,16+7*i]],
      i===0?'#ff956f':'#c3b4f9','currentColor',1,1.35));
    const title=box('wm-title','Weight map'), shape=box('wm-sub');
    const stack=btn('3D stack',()=>setMode('stack')),matrix=btn('Matrix',()=>setMode('matrix'));
    const head=box('wm-head',box('wm-caption',icon,box('',title,shape)),box('wm-nav',stack,matrix));
    const picture=vector('svg',{viewBox:'0 0 600 362',role:'group','aria-label':'Weight locations'});
    const tools=box('wm-tools'),legend=box('wm-guide',txt('','Selected'),txt('','Other edits'),txt('','Candidate'));
    const stage=box('wm-plot',legend,picture,tools),details=box('wm-detail');
    const slider=make('input','');slider.type='range';slider.min=0;slider.step=1;
    slider.setAttribute('aria-label','Inspect block');
    const blockLabel=make('label','','Block');
    const latest=btn('Latest point',()=>choose(points.length-1));
    const foot=box('wm-blocks',blockLabel,slider,latest);
    const section=make('section','wm',head,box('wm-body',stage,details),foot);
    section.setAttribute('aria-label','Weight map');
    container.replaceChildren(section);
    const inspector=history?window.AstraTokenMap.history(container,history):null;
    function inspect(){
      const p=selectedPoint();
      if(!inspector||!p)return;
      history.onOpen?.();
      inspector.open(p);
    }
    slider.oninput=()=>pickBlock(Number(slider.value),true);
    function setMode(v){mode=v;zoom=false;render()}
    function announce(){onBlock(b)}
    function pickBlock(n,notify){
      if(!ok(n,d.total))return;
      if(b!==n)inspector?.close();
      b=n;
      if(points[selected]?.b!==n)selected=points.findLastIndex(p=>p.b===b);
      zoom=false;render();if(notify)announce();
    }
    function choose(i,focusTarget=''){
      if(!points[i])return;
      if(i!==selected)inspector?.close();
      selected=i;b=points[i].b;render();onPoint(i);announce();
      if(focusTarget)details.querySelector(focusTarget)?.focus({preventScroll:true});
    }
    function selectedPoint(){return points[selected]}
    function renderDetails(){
      const point=selectedPoint(),count=points.length;
      const status=txt('wm-status',!point?'Block inspection':point.kind==='candidate'?'Candidate · unconfirmed':
        point.legacy?'Historical observation':point.source==='submitted'?'Submitted edit':'Applied in RAM');
      const copy=btn('Copy coordinates',async()=>{
        const value=(point.tensor||'down_proj.weight')+' · '+coord(point)+' · index '+(point.row*d.cols+point.col);
        try{await navigator.clipboard.writeText(value);copy.textContent='Copied'}
        catch{const t=make('input','');t.value=value;t.readOnly=true;t.setAttribute('aria-label','Coordinates to copy');copy.replaceWith(t);t.select()}
      });
      copy.hidden=!point;
      const cells=[['Block',b],['Row',point?.row],['Column',point?.col]].map(([name,n])=>
        box('',txt('',name),make('b','',n==null?'—':String(n))));
      details.replaceChildren(box('wm-line',status,copy),box('wm-coords',...cells));
      if(point){
        const pair=(k,v)=>box('wm-row',txt('',k),make('code','',v));
        details.append(box('wm-numbers',pair('Before',display(point.before)),pair(point.kind==='candidate'?'Proposed':'After',display(point.value)),
          pair('Change',display(point.delta,true)),pair('Flat index',String(point.row*d.cols+point.col))));
        if(inspector){
          const open=btn('Coordinate history ↗',inspect,'Open coordinate history');
          open.className='wm-history';
          details.append(open);
        }
        const o=point.observation;
        if(o&&typeof o.after==='string'){
          const obs=box('wm-answers',make('strong','','Observed reply · '+({pass:'accepted',miss:'missed',pending:'awaiting review'}[o.grade]||'ungraded')));
          const reply=make('p','');
          if(typeof o.before==='string')reply.append(make('del','',o.before||'Empty reply'),' → ');
          reply.append(make('ins','',o.after||'Empty reply'));obs.append(reply);
          if(o.group>1||o.count>1)obs.append(box('wm-help',(o.group||1)+' weights · '+(o.count||1)+' prompts. This comparison covers the group.'));
          details.append(obs);
        }
      }else details.append(box('wm-empty','No recorded point in this block. Pick a marker or use the list to return to an edit.'));
      if(count){
        const list=make('select','');list.setAttribute('aria-label','Inspect a weight');
        if(!point)list.add(new Option('Choose a point…','',true,true));
        points.forEach((p,i)=>{
          const title=(p.label||'Point '+(i+1))+' · B'+p.b+' / '+p.row+' / '+p.col;
          list.add(new Option(title,String(i),false,i===selected));
        });
        list.onchange=()=>{if(list.value!=='')choose(Number(list.value),'select')};
        const prev=arrow('‹',()=>choose(selected-1,'.wm-prev'),'Previous weight');
        const next=arrow('›',()=>choose(selected+1,'.wm-next'),'Next weight');
        prev.classList.add('wm-prev');next.classList.add('wm-next');
        prev.disabled=selected<1;next.disabled=selected>=count-1;
        details.append(box('wm-track',prev,list,next));
      }
      const same=point&&points.filter(p=>p.b===point.b&&p.row===point.row&&p.col===point.col).length;
      details.append(box('wm-help',(same>1?same+' records at this location. ':'')+
        (point?.tensor||'Down projection')+' · Zero-based indices. Each axis is scaled separately.'));
    }
    function paint(){
      const flat=mode==='matrix', p=selectedPoint(), nodes=[],visible=[];
      const color='#ff9b77';
      let locate;
      if(!flat){
        const cs=Math.cos(angle),sn=Math.sin(angle);
        // Independent normalized coordinates allow narrow matrices to stay readable.
        const P=(col,row,z)=>{
          const x=(col-.5)*334,y=(row-.5)*240;
          return [300+x*cs-y*sn,181+(x*sn+y*cs)*.32-(z-.5)*170];
        };
        const corners=z=>[[0,0],[1,0],[1,1],[0,1]].map(([x,y])=>P(x,y,z));
        const height=fraction(b,d.total),plane=corners(height);
        const faces=corners(0),roof=corners(1);
        const left=faces.reduce((k,v,i)=>v[0]<faces[k][0]?i:k,0);
        for(let k=0;k<4;k++)nodes.push(line([faces[k],roof[k]],'#a196cb',1,.65));
        const stride=Math.max(1,Math.ceil(d.total/56));
        const planes=new Set([0,d.total-1]);
        for(let i=0;i<d.total;i+=stride)planes.add(i);
        for(const i of [...planes].sort((a,b)=>a-b)){
          if(i===b)continue;
          const outline=corners(fraction(i,d.total));
          nodes.push(poly(outline,'#b3a1ff',i===0||i===d.total-1?'#a79bce':'#8375af77',.017,.95));
        }
        nodes.push(poly(plane,'#ff946b',color,.24,2));
        for(let i=1;i<12;i++){
          const u=i/12;
          nodes.push(line([P(u,0,height),P(u,1,height)],'#ffd0bd',.9,.3));
          nodes.push(line([P(0,u,height),P(1,u,height)],'#ffd0bd',.9,.3));
        }
        if(p){
          const u=fraction(p.col,d.cols),v=fraction(p.row,d.rows);
          nodes.push(line([P(u,0,height),P(u,1,height)],'#fff0df',1.7,.92,'5 4'),
            line([P(0,v,height),P(1,v,height)],'#fff0df',1.7,.92,'5 4'),
            line([P(u,v,0),P(u,v,1)],'#ffba9f',1.6,.85,'4 4'));
        }
        const corner=plane[left];
        nodes.push(line([[corner[0]-18,corner[1]],corner],color,2),word(corner[0]-23,corner[1]+5,'B'+b,'#ffbeaa',16,'end'));
        for(const n of [0,d.total-1]){
          const [x,y]=P(...[[0,0],[1,0],[1,1],[0,1]][left],fraction(n,d.total));
          if(Math.abs(y-corner[1])>21)nodes.push(word(x-18,y+5,'B'+n,'#c5bbdf',13,'end'));
        }
        // Name the two front edges even after the stack has rotated.
        const front=faces.reduce((k,v,i)=>v[1]>faces[k][1]?i:k,0);
        for(const i of [(front+3)%4,front]){
          const j=(i+1)%4,x=(faces[i][0]+faces[j][0])*.5,y=(faces[i][1]+faces[j][1])*.5;
          const label=i%2?'Row':'Column';
          nodes.push(word(x,y+23,label,'#e2dafa',14));
        }
        locate=q=>P(fraction(q.col,d.cols),fraction(q.row,d.rows),fraction(q.b,d.total));
      }else{
        const windowFor=(value,total)=>{
          const n=zoom&&p?Math.min(total,33):total;
          const lo=clamp((value||0)-Math.floor(n/2),0,total-n);
          return [lo,lo+n-1];
        };
        const [x0,x1]=windowFor(p?.col,d.cols),[y0,y1]=windowFor(p?.row,d.rows);
        const X=n=>72+496*fraction(n-x0,x1-x0+1),Y=n=>36+268*fraction(n-y0,y1-y0+1);
        nodes.push(word(320,20,'Column','#ece6ff'),word(38,20,'Row','#ece6ff'));
        for(let j=0;j<=16;j++){
          const x=72+496*j/16,y=36+268*j/16;
          nodes.push(line([[x,36],[x,304]],'#bcacec',1,j%4?.18:.4),line([[72,y],[568,y]],'#bcacec',1,j%4?.18:.4));
        }
        for(const [lo,hi,axis] of [[x0,x1,'x'],[y0,y1,'y']]){
          for(const t of new Set([lo,Math.round((lo+hi)/2),hi])){
            nodes.push(axis==='x'?word(X(t),328,t):word(59,Y(t)+5,t,'#e0d9ff',14,'end'));
          }
        }
        if(p)nodes.push(line([[72,Y(p.row)],[568,Y(p.row)]],color,1.5),line([[X(p.col),36],[X(p.col),304]],color,1.5));
        nodes.push(word(320,352,'Block '+b+(zoom?' · Detail':' · Full matrix'),'#ffc1ab',14));
        locate=q=>q.b===b&&q.col>=x0&&q.col<=x1&&q.row>=y0&&q.row<=y1?[X(q.col),Y(q.row)]:null;
      }
      points.forEach((q,i)=>{const pos=locate(q);if(pos)visible.push({q,i,pos})});
      visible.sort((a,b)=>Number(a.i===selected)-Number(b.i===selected));
      for(const {q,i,pos:[x,y]} of visible){
        const active=i===selected,candidate=q.kind==='candidate',color=candidate?'#ffd083':active?'#ff9067':'#c8b6ff';
        const name=coord(q)+' · '+(q.label||q.kind||'Edit');
        const g=vector('g',{role:'button',tabindex:0,'aria-label':name,'aria-pressed':active,
          transform:'translate('+x+','+y+')','data-point':i},vector('title',{},name));
        g.append(vector('circle',{r:16,fill:'transparent'}),vector('circle',{r:active?14:10,fill:color,'fill-opacity':active?.28:.15,
          stroke:color,'stroke-width':1.4,opacity:active?1:.78,class:'wm-ring'}));
        const core={fill:color,stroke:'#211934','stroke-width':2};
        g.append(candidate?vector('rect',{x:-6,y:-6,width:12,height:12,transform:'rotate(45)',...core}):vector('circle',{r:active?8:6,...core}));
        if(active)g.append(vector('circle',{r:3,fill:'#fff'}));
        const activate=(keyboard=false)=>{
          // A click requests this exact cell, even if neighboring markers overlap.
          const index=i;
          choose(index);
          if(inspector)inspect();
          else if(keyboard)picture.querySelector('[data-point="'+index+'"]')?.focus({preventScroll:true});
        };
        g.addEventListener('click',()=>activate());
        g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(true)}});
        nodes.push(g);
      }
      picture.replaceChildren(...nodes);
      picture.setAttribute('aria-label',(flat?'Matrix':'Block stack')+' · '+(p?coord(p):'Block '+b));
    }
    function render(){
      if(!dimensions(d)){section.hidden=true;return}
      section.hidden=false;
      shape.textContent=num(d.total)+' blocks × '+num(d.rows)+' rows × '+num(d.cols)+' columns';
      slider.max=d.total-1;slider.value=b;blockLabel.textContent='Block '+b;
      slider.setAttribute('aria-valuetext','Block '+b+' of 0–'+(d.total-1));
      latest.disabled=!points.length;
      const flat=mode==='matrix';
      stack.setAttribute('aria-pressed',String(!flat));matrix.setAttribute('aria-pressed',String(flat));
      picture.classList.toggle('wm-flat',flat);
      const nav=box('wm-line');
      if(flat){
        const detail=btn(zoom?'Full matrix':'Zoom in',()=>{zoom=!zoom;render()});
        detail.disabled=!selectedPoint();nav.append(detail);
      }else{
        const rotate=t=>{angle+=t;paint()};
        nav.append(arrow('↶',()=>rotate(-Math.PI/8),'Rotate left'),btn('Reset',()=>{angle=origin;paint()},'Reset angle'),arrow('↷',()=>rotate(Math.PI/8),'Rotate right'));
      }
      tools.replaceChildren(txt('',flat?'Select a point':'Drag to rotate'),nav);
      legend.children[2].hidden=!points.some(p=>p.kind==='candidate');
      legend.children[1].hidden=!points.some((p,i)=>i!==selected&&p.kind!=='candidate');
      legend.children[0].textContent=selectedPoint()?.kind==='candidate'?'Selected plane':'Selected';
      renderDetails();paint();
    }
    picture.addEventListener('pointerdown',e=>{
      if(mode!=='stack'||e.button!==0||e.target.closest('g[role=button]'))return;
      drag={x:e.clientX,angle,id:e.pointerId};
      picture.setPointerCapture(e.pointerId);
    });
    picture.addEventListener('pointermove',e=>{
      if(drag?.id!==e.pointerId)return;
      angle=drag.angle+(e.clientX-drag.x)*.012;paint();
    });
    picture.addEventListener('lostpointercapture',()=>{drag=null});
    picture.addEventListener('dblclick',()=>{angle=origin;paint()});
    function update(input){
      const incoming=input||{},old=selectedPoint(),oldKey=d.key;
      d=incoming;
      if(oldKey!==d.key||!dimensions(d))inspector?.close();
      if(!dimensions(d)){section.hidden=true;selected=-1;points=[];return}
      const clean=(d.points||[]).filter(p=>inside(p,d));
      points=clean.slice(-128);
      let i=points.indexOf(d.points?.[d.focus]);
      if(d.key===oldKey&&old){
        const retained=points.findIndex(q=>q.b===old.b&&q.row===old.row&&q.col===old.col&&q.at===old.at&&q.label===old.label&&q.kind===old.kind);
        if(retained>=0)i=retained;
      }
      if(oldKey!==d.key)zoom=false;
      b=i>=0?points[i].b:ok(d.block,d.total)?d.block:points.at(-1)?.b??0;
      selected=i>=0?i:points.findLastIndex(p=>p.b===b);
      render();
    }
    section.hidden=true;
    return {update,inspect,selectBlock:n=>pickBlock(n,false),selectPoint:i=>choose(i)};
  }
  window.AstraWeightMap={mount};
})();

/* Exact changed-word lookup for measured reply pairs. The hosted query stays private. */
(() => {
  "use strict";
  const el=(name,cls,...content)=>{
    const n=document.createElement(name);n.className=cls;n.append(...content);return n;
  };
  const clean=t=>t.toLowerCase().replaceAll('’',"'").normalize('NFC');
  const rx=/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu;
  const count=(s,w)=>(clean(s).match(rx)||[]).filter(t=>t===w).length;
  function localLookup(rows,{word,direction,offset}){
    const matches=[];
    for(const entry of rows){
      if(typeof entry.before!=='string'||typeof entry.after!=='string')continue;
      const n=count(entry.after,word)-count(entry.before,word);
      if(!n)continue;
      const change=n>0?'added':'removed';
      if(direction==='either'||direction===change)matches.push({...entry,direction:change});
    }
    matches.reverse();
    return {total:matches.length,offset,next:matches.length>offset+12?offset+12:null,results:matches.slice(offset,offset+12)};
  }
  function mountWords(container,{query,onResult,example='',onClear=()=>{},scope='This run'}){
    const root=el('section','wm-dir'),input=el('input',''),filter=el('select','');
    root.setAttribute('aria-label','Word history');
    input.type='search';input.maxLength=64;input.required=true;input.autocomplete='off';
    input.placeholder=example?'Try “'+example+'”':'Enter one word';
    input.setAttribute('aria-label','Word to look up');filter.setAttribute('aria-label','Direction of word change');
    for(const [v,t] of [['either','Added or removed'],['added','Added'],['removed','Removed']])filter.add(new Option(t,v));
    const submit=el('button','','Find edits');submit.type='submit';
    const clear=el('button','','Clear');clear.type='button';clear.hidden=true;
    const form=el('form','',input,filter,submit,clear),msg=el('div','wd-note'),out=el('div','wd-out'),pages=el('div','wd-pages');
    msg.setAttribute('role','status');
    const note=el('small','',scope+' · Search words that appeared or disappeared after a repair. Each match describes the whole edit and its observed reply.');
    root.append(el('h3','','Find edits by word'),note,form,msg,out,pages);
    container.append(root);
    let ticket=0;
    function reset(){
      ++ticket;submit.disabled=false;input.value='';filter.value='either';clear.hidden=true;
      msg.textContent='';out.replaceChildren();pages.replaceChildren();onClear();
    }
    clear.onclick=reset;
    const marked=(s,w)=>{
      const part=el('span','');let start=0;
      for(const m of s.matchAll(rx)){
        if(clean(m[0])!==w)continue;
        part.append(s.slice(start,m.index),el('mark','',m[0]));start=m.index+m[0].length;
      }
      part.append(s.slice(start));return part;
    };
    async function search(offset=0){
      const word=clean(input.value.trim()),direction=filter.value,id=++ticket;
      msg.textContent='';out.replaceChildren();pages.replaceChildren();clear.hidden=false;
      if((word.match(rx)||[])[0]!==word){msg.textContent='Enter one word without surrounding punctuation.';return}
      submit.disabled=true;msg.textContent='Searching recorded changes…';
      try{
        const doc=await query({word,direction,offset});if(id!==ticket)return;
        msg.textContent=(doc.total?doc.total+' matching '+(doc.total===1?'reply':'replies')+' for “'+word+'”.':'No measured changes for “'+word+'” here.')+
          (doc.indexing?' More history can be indexed.':'');
        for(const item of doc.results){
          const label=item.label||[item.chapter?'Chapter '+item.chapter:null,item.at?new Date(item.at*1000).toLocaleString():null].filter(Boolean).join(' · ');
          const r=el('div','wd-item'),p=item.patch[0];
          const jump=el('button','',item.patch.length>1?'Show '+item.patch.length+' weights':'B'+p.b+' / '+p.row+' / '+p.col+' ↗');
          jump.type='button';jump.setAttribute('aria-label','Locate '+item.patch.map(q=>'block '+q.b+' row '+q.row+' column '+q.col).join(', '));
          jump.onclick=()=>{
            for(const other of out.querySelectorAll('button'))other.setAttribute('aria-pressed',String(other===jump));
            onResult(item);
          };
          const original=marked(item.before,word),changed=marked(item.after,word);
          if(!item.before)original.append('Empty reply');
          if(!item.after)changed.append('Empty reply');
          r.append(el('div','wd-choice',el('span','',original,' → ',changed),jump),
            el('small','',[item.direction==='added'?'Added':'Removed',label,
                {pass:'accepted',miss:'missed',pending:'awaiting review'}[item.grade]].filter(Boolean).join(' · ')));
          for(const later of item.later||[]){
            const stamp=later.at?new Date(later.at*1000).toLocaleString():later.label||'';
            r.append(el('small','','Later check · '+stamp+' · ',marked(later.text||'Empty reply',word)));
          }
          out.append(r);
        }
        const nav=(label,start)=>{const b=el('button','',label);b.type='button';b.onclick=()=>search(start);pages.append(b)};
        if(offset>0)nav('Previous',Math.max(0,offset-12));
        if(doc.next!=null)nav('Next',doc.next);
        if(doc.indexing)nav('Index more',0);
        if(doc.total)pages.append(el('small','','Select a result to locate its weights. Other edits may also affect later replies.'));
      }catch(err){if(id===ticket)msg.textContent=err.message||'Search unavailable.'}
      finally{if(id===ticket)submit.disabled=false}
    }
    form.onsubmit=e=>{e.preventDefault();search()};
    return {reset,refresh:()=>{if(input.value.trim())search()}};
  }
  Object.assign(window.AstraWeightMap,{mountWords,localLookup});
})();
