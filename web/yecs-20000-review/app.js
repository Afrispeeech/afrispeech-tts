'use strict';
(()=>{
const d=window.LISTENING_DATA,$=id=>document.getElementById(id);if(!d)return;
const store='afrispeech-yecs-12000-20000-review-v1',allowed=new Set(d.prompts.flatMap(p=>d.seeds.map(s=>p.id+'|'+s)));
let scope='codeswitch',state={metadata_sha256:d.metadata_sha256,reviews:{},references:{}};
const object=x=>x&&typeof x==='object'&&!Array.isArray(x);
function valid(x){return object(x)&&Object.entries(x).every(([k,v])=>allowed.has(k)&&object(v)&&['baseline','pilot'].every(a=>v[a]===undefined||(object(v[a])&&['raw','ema'].every(w=>v[a][w]===undefined||object(v[a][w])))))}
function validReferences(x){return object(x)&&Object.entries(x).every(([k,v])=>Object.hasOwn(d.references,k)&&object(v))}
try{const x=JSON.parse(localStorage.getItem(store)||'null');if(x?.metadata_sha256===d.metadata_sha256&&valid(x.reviews)&&validReferences(x.references||{}))state=x}catch(e){}state.references??={};
function n(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e}
function opt(s,v,t){const e=n('option',null,t);e.value=String(v);s.append(e)}
function pause(){document.querySelectorAll('audio').forEach(a=>a.pause())}
function progress(){const done=Object.entries(state.reviews).filter(([k,r])=>['baseline','pilot'].every(a=>['raw','ema'].every(w=>r[a]?.[w]?.coverage)));$('progress').textContent=done.length+' of 48 prompt/seed comparisons reviewed · '+done.filter(([k])=>k.startsWith(scope+'-')).length+' of 24 in this set. Each comparison contains four generated recordings.'}
function save(){try{localStorage.setItem(store,JSON.stringify(state));progress()}catch(e){$('status').textContent='Browser storage unavailable. Export your review before leaving.'}}
function field(box,record,key,label,choices,id){const l=n('label',null,label),s=n('select');s.id=id+'-'+key;l.htmlFor=s.id;opt(s,'','Choose a response');choices.forEach(([v,t])=>opt(s,v,t));s.value=record[key]||'';s.onchange=()=>{record[key]=s.value;save()};box.append(l,s)}
function audio(row,label){const box=n('div'),a=n('audio');a.controls=true;a.preload='none';a.src=d.site_asset_map?.[row.audio]||row.audio;a.setAttribute('aria-label',label);a.onplay=()=>document.querySelectorAll('audio').forEach(other=>{if(other!==a)other.pause()});a.onerror=()=>{$('status').textContent='An audio file did not load. Refresh and try again.'};box.append(a,n('p','muted',row.seconds.toFixed(2)+' seconds'));return box}
const coverage=[['complete','All intended words spoken'],['partial','Some words missing'],['unintelligible','Mostly unintelligible'],['unsure','Unsure']];
function render(){pause();const p=d.prompts.find(p=>p.id===$('prompt').value),seed=Number($('seed').value),key=p.id+'|'+seed,mixed=p.scope==='codeswitch',review=state.reviews[key]??={};
 const text=$('text');text.replaceChildren(n('span','badge',(mixed?'Recorded code-switching':'Yoruba control')+' · '+p.word_count+' words'),n('p','transcript',p.text));
 text.append(n('p','muted','Exact source transcript. Same text, voice, seed and inference settings across all four players.'));
 const players=$('players');players.replaceChildren();for(const arm of ['baseline','pilot']){const record=review[arm]??={};for(const w of ['raw','ema']){const r=d.results.find(r=>r.prompt_id===p.id&&r.arm===arm&&r.weights===w&&r.seed===seed),rating=record[w]??={},id=key+'-'+arm+'-'+w,card=n('article','player '+arm);
 card.append(n('p','checkpoint-label',arm==='baseline'?'12,000-step YECS baseline':'20,000-step continuation'),n('h2',null,d.models[arm].step.toLocaleString()+' steps · '+w.toUpperCase()),audio(r,d.models[arm].step+' steps '+w.toUpperCase()));
 if(r.capped)card.append(n('p','warning','Reached the 45-second limit. Check for repetition or an incomplete ending.'));
 if(r.samples_over_pcm16_range){const flag=n('details');flag.append(n('summary',null,'Audio export note'),n('p',null,r.samples_over_pcm16_range+' generated samples exceeded the WAV export range. Check for audible distortion.'));card.append(flag)}
 const chunks=n('details');chunks.append(n('summary',null,'Actual model input'));r.prepared_chunks.forEach(c=>chunks.append(n('p','transcript',c)));card.append(chunks);
 field(card,rating,'coverage','Overall word coverage',coverage,id);
 if(mixed)field(card,rating,'englishCoverage','English word coverage',coverage,id);
 field(card,rating,'yorubaCoverage','Yoruba word coverage',coverage,id);
 if(mixed)field(card,rating,'englishPronunciation','English pronunciation',[['clear','Clear and understandable'],['needs_work','Needs improvement'],['unclear','Mostly unclear'],['unsure','Unsure']],id);
 field(card,rating,'tone','Yoruba pronunciation and tones',[['good','Good enough for this sample'],['needs_work','Needs improvement'],['poor','Poor'],['unsure','Unsure / cannot judge']],id);
 field(card,rating,'ending','Complete ending',[['complete','Full ending spoken'],['partial','Partly missing'],['missing','Ending missing'],['unsure','Unsure']],id);
 field(card,rating,'repetition','Repetition or added speech',[['none','None noticed'],['some','Some'],['severe','Severe'],['unsure','Unsure']],id);
 if(mixed)field(card,rating,'transition','Language transitions',[['smooth','Smooth and understandable'],['awkward','Awkward pauses or accent/voice shifts'],['failed','Switch failed or words disappeared'],['unsure','Unsure']],id);
 field(card,rating,'quality','Audio quality',[['clean','Clear'],['artifacts','Some noise or artifacts'],['poor','Very poor'],['unsure','Unsure']],id);players.append(card)}}
 const comparison=$('comparison');comparison.replaceChildren();const choices=[['20000','20,000 is better'],['12000','12,000 is better'],['same','About the same'],['neither','Neither acceptable'],['unsure','Unsure']];
 field(comparison,review,'rawPreference','Compare RAW across checkpoints',choices,key);
 field(comparison,review,'emaPreference','Compare EMA across checkpoints',choices,key);
 field(comparison,review,'best','Best overall version',[['baseline_raw','12,000 RAW'],['baseline_ema','12,000 EMA'],['pilot_raw','20,000 RAW'],['pilot_ema','20,000 EMA'],['same','About the same'],['neither','None acceptable'],['unsure','Unsure']],key);
 field(comparison,review,'coverageChange','Word coverage after code-switching training',[['better','Fewer missing words'],['same','About the same'],['worse','More missing words'],['unsure','Unsure']],key);
 $('notes').value=review.notes||'';$('notes').oninput=()=>{review.notes=$('notes').value;save()};
 const reference=$('reference'),record=state.references[p.id]??={};reference.replaceChildren(n('p','transcript',p.text),audio(d.references[p.id],'Original human recording'));
 field(reference,record,'matchesText','Does the human recording match the transcript?',[['yes','Yes'],['partly','Partly'],['no','No'],['unsure','Unsure']],p.id);
 $('voice').replaceChildren(n('h3',null,'Shared non-YECS voice prompt'),audio(d.voices.baseline,'Shared voice prompt'));progress();}
function choose(s){pause();scope=s;for(const k of ['codeswitch','yoruba'])$(k).setAttribute('aria-pressed',String(s===k));$('prompt').replaceChildren();d.prompts.filter(p=>p.scope===s).forEach((p,i)=>opt($('prompt'),p.id,'Prompt '+(i+1)+' · '+p.word_count+' words'));render()}
for(const [i,s] of d.seeds.entries())opt($('seed'),s,'Seed '+(i+1)+' · '+s);for(const s of ['codeswitch','yoruba'])$(s).onclick=()=>choose(s);
for(const id of ['prompt','seed'])$(id).onchange=render;$('next').onclick=()=>{$('prompt').selectedIndex=($('prompt').selectedIndex+1)%$('prompt').options.length;render()};$('pause').onclick=pause;
$('export').onclick=()=>{const payload={project:'Afrispeech Yoruba YECS pilot listening',pack_id:d.pack_id,metadata_sha256:d.metadata_sha256,frozen_evaluation_plan_sha256:d.frozen_evaluation_plan_sha256,models:d.models,prompts:d.prompts,seeds:d.seeds,generation_mode:d.generation_mode,exported_at:new Date().toISOString(),reviews:state.reviews,reference_checks:state.references};const u=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'})),a=n('a');a.href=u;a.download='afrispeech-yecs-12000-20000-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);$('status').textContent='Review exported. Return the JSON in our chat.'};
$('import').onclick=()=>$('import-file').click();$('import-file').onchange=async()=>{try{const f=$('import-file').files[0];if(!f)return;const x=JSON.parse(await f.text());if(x.pack_id!==d.pack_id||x.metadata_sha256!==d.metadata_sha256||!valid(x.reviews)||!validReferences(x.reference_checks||{}))throw Error();state={metadata_sha256:d.metadata_sha256,reviews:x.reviews,references:x.reference_checks||{}};save();render();$('status').textContent='Review restored.'}catch(e){$('status').textContent='That file is not a valid review for this pack.'}finally{$('import-file').value=''}};
$('app').hidden=false;$('status').textContent='192 generated recordings · 48 matched four-player comparisons · human evaluation pending';choose('codeswitch');
})();
