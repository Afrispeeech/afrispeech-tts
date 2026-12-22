'use strict';
(() => {
const d=window.LISTENING_DATA,$=id=>document.getElementById(id),storage='afrispeech-igbo-hausa-20000-review-v1';
if(!d)return;
const names={igbo:'Igbo',hausa:'Hausa'};let language='igbo',state={pairs:{},references:{}};
try{const saved=JSON.parse(localStorage.getItem(storage)||'null');if(saved?.metadata_sha256===d.metadata_sha256)state=saved}catch(e){}
state.pairs??={};state.references??={};state.metadata_sha256=d.metadata_sha256;
function node(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n}
function option(select,value,text){const o=node('option',null,text);o.value=String(value);select.append(o)}
function pause(){document.querySelectorAll('audio').forEach(a=>a.pause())}
function progress(){const pairs=Object.values(state.pairs),complete=pairs.filter(p=>p.raw?.coverage&&p.ema?.coverage).length;const current=Object.entries(state.pairs).filter(([k,p])=>k.startsWith(language+'-')&&p.raw?.coverage&&p.ema?.coverage).length;$('progress').textContent=current+' of 24 '+names[language]+' pairs reviewed · '+complete+' of 48 pairs overall. Seeds are repeated generations of the same text.'}
function save(){try{localStorage.setItem(storage,JSON.stringify(state));progress()}catch(e){$('status').textContent='Browser storage is unavailable. Export your review before leaving.'}}
function field(parent,record,key,label,choices,id){const l=node('label',null,label),s=node('select');s.id=id+'-'+key;l.htmlFor=s.id;option(s,'','Choose a response');choices.forEach(([v,t])=>option(s,v,t));s.value=record[key]||'';s.onchange=()=>{record[key]=s.value;save()};parent.append(l,s)}
function audio(row,label){const box=node('div');const a=node('audio');a.controls=true;a.preload='none';a.src=row.audio;a.setAttribute('aria-label',label);a.onplay=()=>document.querySelectorAll('audio').forEach(other=>{if(other!==a)other.pause()});a.onerror=()=>{$('status').textContent='An audio file did not load. Refresh the page and try again.'};box.append(a,node('p','muted',row.seconds.toFixed(2)+' seconds'));return box}
function render(){pause();const item=d.inputs.find(i=>i.id===$('prompt').value),seed=Number($('seed').value),key=item.id+'|'+seed,pair=state.pairs[key]??={},ref=state.references[item.id]??={};
 const text=$('transcript');text.replaceChildren(node('span','badge',names[language]+' · Text '+(Number(item.id.split('-').at(-1))+1)+' · '+item.word_count+' words'),node('p','transcript',item.text),node('p','muted','Human reference: '+item.seconds.toFixed(2)+' seconds. Compare the spoken words, not duration alone.'));
 const details=node('details','reference');details.append(node('summary',null,'Listen to the human text reference'),audio(item,'Human reference · '+names[language]),node('p','muted','Original spoken text. The synthesis uses the separate voice prompt shown below.'));text.append(details);
 field(text,ref,'matchesText','Does the human reference match the written text?',[['yes','Yes'],['partly','Partly'],['no','No'],['unsure','Unsure']],item.id+'-reference');
 const players=$('players');players.replaceChildren();for(const kind of ['raw','ema']){const result=d.results.find(r=>r.input_id===item.id&&r.seed===seed&&r.weights===kind),record=pair[kind]??={},card=node('article','player '+kind);card.append(node('h2',null,kind.toUpperCase()),node('p','muted',kind==='raw'?'Current model weights · 20,000 steps':'Moving-average weights · 20,000 steps'),audio(result,kind.toUpperCase()+' · '+names[language]));
 if(result.capped)card.append(node('p','warning','Reached the 30-second limit. This recording may be incomplete or repetitive.'));
 if(result.samples_over_pcm16_range){const note=node('details');note.append(node('summary',null,'Audio export note'),node('p',null,'The generated waveform had '+result.samples_over_pcm16_range+' samples above the WAV export range. Check for audible distortion. Original recordings are unchanged.'));card.append(note)}
 const chunks=node('details');chunks.append(node('summary',null,'Text sent to the model'));result.prepared_chunks.forEach(t=>chunks.append(node('p',null,t)));card.append(chunks);
 for(const [name,label,choices]of [
 ['improvement','Word coverage compared with the same weight type at 10,000 steps',[['better','More complete'],['same','About the same'],['worse','Less complete'],['unsure','Unsure']]],
 ['coverage','Word coverage',[['complete','All intended words spoken'],['partial','Some words missing'],['unintelligible','Mostly unintelligible'],['unsure','Unsure']]],
 ['ending','Full ending',[['complete','Full ending spoken'],['partial','Partly missing'],['missing','Ending missing'],['unsure','Unsure']]],
 ['repetition','Repetition or added speech',[['none','None noticed'],['some','Some'],['severe','Severe'],['unsure','Unsure']]],
 ['pronunciation','Pronunciation and tones',[['good','Good enough for this sample'],['needs_work','Needs improvement'],['poor','Poor'],['unsure','Unsure / cannot judge']]],
 ['pace','Speaking pace',[['natural','Natural'],['too_fast','Too fast'],['too_slow','Too slow'],['uneven','Uneven'],['unsure','Unsure']]],
 ['quality','Audio quality',[['clean','Clear'],['some_artifacts','Some noise or artifacts'],['poor','Very poor'],['unsure','Unsure']]]])field(card,record,name,label,choices,key+'-'+kind);players.append(card)}
 const history=$('baseline-players');history.replaceChildren();for(const kind of ['raw','ema']){const old=d.baselines.find(r=>r.input_id===item.id&&r.seed===seed&&r.weights===kind),card=node('article','player '+kind);card.append(node('h2',null,kind.toUpperCase()+' · 10,000 steps'),audio(old,'Historical '+kind.toUpperCase()+' · 10,000 steps'));history.append(card)}
 const overall=$('overall');overall.replaceChildren();field(overall,pair,'preference','Which version do you prefer?',[['raw','RAW'],['ema','EMA'],['same','About the same'],['neither','Neither acceptable'],['unsure','Unsure']],key);
 $('notes').value=pair.notes||'';$('notes').oninput=()=>{pair.notes=$('notes').value;save()};
 const voice=d.voices[language];$('voice').replaceChildren(node('h3',null,names[language]+' · shared voice prompt'),audio(voice,'Shared '+names[language]+' voice prompt'),node('p',null,voice.text));progress();}
function chooseLanguage(lang){pause();language=lang;for(const name of d.languages)$(name).setAttribute('aria-pressed',String(name===lang));const select=$('prompt');select.replaceChildren();d.inputs.filter(i=>i.language===lang).forEach((item,index)=>option(select,item.id,'Text '+(index+1)+' · '+item.word_count+' words'));render()}
for(const [i,seed]of d.seeds.entries())option($('seed'),seed,'Seed '+(i+1)+' · '+seed);
for(const lang of d.languages)$(lang).onclick=()=>chooseLanguage(lang);
$('prompt').onchange=render;$('seed').onchange=render;
for(const [id,step]of [['previous',-1],['next',1]])$(id).onclick=()=>{const s=$('prompt');s.selectedIndex=(s.selectedIndex+step+s.options.length)%s.options.length;render()};
$('pause').onclick=pause;
$('export').onclick=()=>{const payload={project:'Afrispeech Igbo and Hausa RAW/EMA listening',pack_id:d.pack_id,metadata_sha256:d.metadata_sha256,step:d.step,models:d.models,baseline_models:d.baseline_models,baseline_metadata_sha256:d.baseline_metadata_sha256,inputs:d.inputs,seeds:d.seeds,exported_at:new Date().toISOString(),reviews:state.pairs,reference_checks:state.references};const u=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'})),a=node('a');a.href=u;a.download='afrispeech-igbo-hausa-20000-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);$('status').textContent='Review exported. Return the downloaded JSON file in our chat.'};
$('import').onclick=()=>$('import-file').click();$('import-file').onchange=async()=>{try{const file=$('import-file').files[0];if(!file)return;const x=JSON.parse(await file.text());if(x.pack_id!==d.pack_id||x.metadata_sha256!==d.metadata_sha256||!x.reviews||typeof x.reviews!=='object'||Array.isArray(x.reviews))throw Error();state={metadata_sha256:d.metadata_sha256,pairs:x.reviews,references:x.reference_checks||{}};save();render();$('status').textContent='Review restored from your file.'}catch(e){$('status').textContent='That file is not a review for this listening pack.'}finally{$('import-file').value=''}};
$('app').hidden=false;$('status').textContent='96 generated examples · 48 matched pairs · 20,000-step development checkpoints with historical 10,000-step audio';chooseLanguage('igbo');
})();
