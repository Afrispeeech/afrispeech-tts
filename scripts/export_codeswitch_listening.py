"""Exploratory English/native sentence-boundary switching with matched monolingual controls."""
import argparse
import hashlib
import json
import copy
from pathlib import Path
import shutil
import threading
import zipfile
from export_separate_language_listening import read, write
from prepare_mms_training_data import sha

LANGUAGES=['yoruba','igbo','hausa']
SEEDS=[20261206,20261207,20261208]
WEIGHTS=['raw','ema']
CASES=['native_a','native_b','english','en_native','native_en','native_en_native']
ENGLISH=['Please confirm the meeting for tomorrow morning.','Send the report to my email before Friday.']


def sentence(text):
    text=text.strip()
    return text if text.endswith(('.', '?', '!')) else text+'.'


def cases_for(a,b,english,language):
    a,b=sentence(a),sentence(b)
    return {'native_a':[(language,a)],'native_b':[(language,b)],'english':[('en',english)],
            'en_native':[('en',english),(language,a)],'native_en':[(language,a),('en',english)],
            'native_en_native':[(language,a),('en',english),(language,b)]}


def prepare(tts_root,out):
    import numpy as np
    import soundfile as sf
    from tokenizers import Tokenizer
    tts_root,out=Path(tts_root),Path(out)
    p=tts_root/'pocket-training/2026-12-06-v1';s=tts_root/'language-training/2026-12-19-v1'
    (out/'audio').mkdir(parents=True,exist_ok=False)
    models,assets,voices,refs,groups,inputs={},{},{},{},[],[]
    for lang in LANGUAGES:
        if lang=='yoruba':
            root=p;train=p/'pacing-training-v1/control';step=11000
            past=read(p/'pacing-training-review-v1/report.json')
            if not (p/'pacing-training-review-v1/_SUCCESS').is_file() or read(train/'training-exit.json')['exit_code']!=0:raise ValueError('Yoruba control incomplete')
            checkpoint=train/'run/checkpoint_00011000.pt';expected=past['models']['control']['checkpoint_sha256']
            plan=read(p/'pilot-training/plan.json');voice_hash=past['voice_prompt_sha256']
            decisions=[json.loads(l) for l in (tts_root/'quality-review-decisions/2026-11-24/review-decisions.jsonl').read_text().splitlines()]
            voice=next(v for v in decisions if v['keep_decision'] and v['source_audio_sha256']==voice_hash)
            voice_path=Path(voice['audio_path']);variant='11,000-step original-data control; paced arm not selected'
        else:
            root=s/lang;step=10000;train=root/'continuation-10000';verified=read(train/'verification.json')
            if not (train/'_VERIFIED').is_file() or verified['step']!=step:raise ValueError('Unverified source model')
            checkpoint=train/'run/checkpoint_00010000.pt';expected=verified['checkpoint_sha256'];plan=read(root/'pilot-training/plan.json')
            voice=read(s/'raw-ema-listening-v1/private-metadata.json')['voices'][lang]
            voice_path=Path(voice['source_path']);voice_hash=voice['source_sha256'];variant='10,000-step separate-language model; 20,000-step run still active at selection'
        token=root/'tokenizer/tokenizer.json';teacher=root/'teacher-local.yaml';manifest=root/'pilot-training/validation.jsonl'
        if sha(checkpoint)!=expected or sha(token)!=plan['tokenizer_json_sha256'] or sha(manifest)!=plan['manifest_sha256']['validation'] or sha(voice_path)!=voice_hash:
            raise ValueError('Pinned model, tokenizer, validation manifest or voice changed')
        models[lang]={'step':step,'variant':variant,'checkpoint_sha256':expected,'tokenizer_sha256':sha(token),
                      'teacher_config_sha256':sha(teacher),'validation_manifest_sha256':sha(manifest)}
        assets[lang]={'checkpoint':str(checkpoint),'tokenizer':str(token),'teacher':str(teacher)}
        tokenizer=Tokenizer.from_file(str(token))
        def export_reference(path,name):
            samples,rate=sf.read(path,dtype='float32')
            if not len(samples) or not np.isfinite(samples).all() or not np.any(samples):raise ValueError('Invalid reference')
            subtype=sf.info(path).subtype;subtype=subtype if subtype in ['PCM_16','PCM_24','PCM_32'] else 'FLOAT'
            dest=out/'audio'/name;sf.write(dest,samples,rate,subtype=subtype);back,check=sf.read(dest,dtype='float32')
            if check!=rate or not np.array_equal(samples,back):raise ValueError('Reference export changed decoded samples')
            return {'audio':'audio/'+name,'sha256':sha(dest),'source_sha256':sha(path),'seconds':len(samples)/rate,'sample_rate':rate}
        voices[lang]=dict(export_reference(voice_path,lang+'-voice.wav'),source_path=str(voice_path))
        pool=[json.loads(l) for l in manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
        pool=[r for r in pool if r['path']!=str(voice_path)]
        pool.sort(key=lambda r:(len(r['transcript'].split()),hashlib.sha256(r['path'].encode()).hexdigest()))
        selected=[pool[round((len(pool)-1)*q)] for q in [.18,.42,.68,.94]]
        if len({r['path'] for r in selected})!=4:raise ValueError('Repeated native control')
        for g in range(2):
            gid=lang+'-'+str(g);a,b=selected[g*2:g*2+2];ids=[]
            for kind,row in [('a',a),('b',b)]:
                rid=gid+'-'+kind;ids.append(rid);refs[rid]=dict(export_reference(row['path'],rid+'-reference.wav'),text=row['transcript'],language=lang)
            groups.append({'id':gid,'language':lang,'title':'Meeting' if g==0 else 'Email and report',
                           'english':ENGLISH[g],'native_a':ids[0],'native_b':ids[1]})
            for case,parts in cases_for(a['transcript'],b['transcript'],ENGLISH[g],lang).items():
                text=' '.join(t for _,t in parts);encoded=tokenizer.encode(text)
                if tokenizer.decode(encoded.ids)!=text or tokenizer.token_to_id('<unk>') in encoded.ids:raise ValueError('Tokenizer changed code-switch prompt')
                inputs.append({'id':gid+'-'+case,'language':lang,'group_id':gid,'case':case,'text':text,
                    'segments':[{'language':l,'text':t} for l,t in parts], 'word_count':len(text.split()),
                    'token_count':len(encoded.ids),'unknown_tokens':0,'exact_tokenizer_roundtrip':True,
                    'native_reference_ids':ids,'reference_id':ids[0] if case=='native_a' else ids[1] if case=='native_b' else None})
    d={'pack_id':'english-codeswitch-v1','languages':LANGUAGES,'models':models,'assets':assets,'voices':voices,
       'references':refs,'groups':groups,'inputs':inputs,'seeds':SEEDS,'weights':WEIGHTS,'cases':CASES,
       'eos_threshold':-4.0,'duration_cap_seconds':45,'max_tokens':50,'generation_mode':'automatic B chunking',
       'prompt_scope':'Constructed exploratory sentence-boundary switching; not a native-approved within-sentence code-switch benchmark. Source utterances may contain loanwords. English and native sentences are not claimed to be translations or a coherent dialogue.',
       'text_policy':'Native source transcripts retained in reference metadata; only terminal punctuation is appended when missing to create sentence boundaries. No letters or tone marks replaced.',
       'reference_scope':'Human recordings cover native source controls only. There is no human reference for the English-only or constructed mixed prompts. Separate native reference clips are not a continuous mixed-language recording.',
       'final_test_used':False,'linguistic_review_pending':True,'quality_accepted':False,'source_audio_modified':False}
    write(out/'private-metadata.json',d);(out/'private-metadata.sha256').write_text(sha(out/'private-metadata.json'))
    print(json.dumps({'inputs':len(inputs),'expected_outputs':len(inputs)*6,'models':models}),flush=True)


def prepare_single(source,out):
    source,out=Path(source),Path(out)
    if sha(source/'private-metadata.json')!=(source/'private-metadata.sha256').read_text():raise ValueError('Source metadata changed')
    d=copy.deepcopy(read(source/'private-metadata.json'))
    (out/'audio').mkdir(parents=True,exist_ok=False)
    for row in list(d['voices'].values())+list(d['references'].values()):
        if sha(source/row['audio'])!=row['sha256']:raise ValueError('Reference changed')
        shutil.copyfile(source/row['audio'],out/row['audio'])
    d.update(pack_id='english-codeswitch-singlecall-v1',max_tokens=10000,single_call_required=True,
             generation_mode='single generation call per prompt; 10000-token splitting threshold; exactly one prepared chunk required',
             source_preparation_sha256=sha(source/'private-metadata.json'))
    write(out/'private-metadata.json',d);(out/'private-metadata.sha256').write_text(sha(out/'private-metadata.json'))
    print(json.dumps({'inputs':len(d['inputs']),'expected_outputs':len(d['inputs'])*6,'single_call_required':True}),flush=True)


def prepare_20000(source,out,tts_root):
    """Freeze the previous comparison; change only Igbo/Hausa checkpoint identity."""
    source,out,tts_root=Path(source),Path(out),Path(tts_root)
    if not (source/'_SUCCESS').is_file():raise ValueError('Source pack incomplete')
    if sha(source/'private-metadata.json')!=(source/'private-metadata.sha256').read_text():raise ValueError('Source metadata changed')
    d=copy.deepcopy(read(source/'private-metadata.json'))
    prior=read(source/'report.json')
    if not d.get('single_call_required') or prior['single_chunk_outputs']!=216:raise ValueError('Source is not single-call')
    for lang in ['igbo','hausa']:
        train=tts_root/'language-training/2026-12-19-v1'/lang/'continuation-20000'
        verified=read(train/'verification.json')
        if not (train/'_VERIFIED').is_file() or read(train/'training-exit.json')['exit_code']!=0 or verified['step']!=20000:raise ValueError('Unverified 20000 checkpoint')
        if not all(verified[k] for k in ['finite_training_and_validation_metrics','finite_model_ema_optimizer','exported_model_reloaded']):raise ValueError('Checkpoint verification failed')
        checkpoint=train/'run/checkpoint_00020000.pt'
        if sha(checkpoint)!=verified['checkpoint_sha256']:raise ValueError('Checkpoint changed')
        d['models'][lang].update(step=20000,variant='20,000-step separate-language model; matched to the frozen 10,000-step code-switch pack',checkpoint_sha256=verified['checkpoint_sha256'])
        d['assets'][lang]['checkpoint']=str(checkpoint)
    (out/'audio').mkdir(parents=True,exist_ok=False)
    for row in list(d['voices'].values())+list(d['references'].values()):
        if sha(source/row['audio'])!=row['sha256']:raise ValueError('Source reference changed')
        shutil.copyfile(source/row['audio'],out/row['audio'])
    for shard in range(6):
        rows=read(source/('results-'+str(shard)+'.json'))
        for row in rows:
            if row['language']!='yoruba' or sha(source/row['audio'])!=row['sha256']:raise ValueError('Yoruba reuse changed')
            shutil.copyfile(source/row['audio'],out/row['audio'])
        write(out/('results-'+str(shard)+'.json'),rows);(out/('_SUCCESS-'+str(shard))).touch()
    d.update(pack_id='english-codeswitch-singlecall-20000-v1',comparison_source_pack=prior['pack_id'],
             comparison_source_metadata_sha256=prior['metadata_sha256'],reused_languages=['yoruba'],
             regenerated_languages=['igbo','hausa'],source_preparation_sha256=sha(source/'private-metadata.json'))
    write(out/'private-metadata.json',d);(out/'private-metadata.sha256').write_text(sha(out/'private-metadata.json'))
    print(json.dumps({'expected_outputs':216,'reused_yoruba_outputs':72,'new_outputs':144,'models':d['models']}),flush=True)


def generate(out,shard):
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import split_into_best_sentences,prepare_text_prompt
    from diagnose_pocket_yoruba import words
    out=Path(out);d=read(out/'private-metadata.json')
    if sha(out/'private-metadata.json')!=(out/'private-metadata.sha256').read_text():raise ValueError('Metadata changed')
    lang,kind,seed=LANGUAGES[shard//6],WEIGHTS[(shard//3)%2],SEEDS[shard%3];asset=d['assets'][lang];info=d['models'][lang]
    for key,expected in [('checkpoint','checkpoint_sha256'),('tokenizer','tokenizer_sha256'),('teacher','teacher_config_sha256')]:
        if sha(asset[key])!=info[expected]:raise ValueError('Inference asset changed')
    voice=d['voices'][lang]
    if sha(voice['source_path'])!=voice['source_sha256']:raise ValueError('Voice changed')
    cfg=yaml.safe_load(Path(asset['teacher']).read_text());cfg['flow_lm']['lookup_table']['tokenizer_path']=asset['tokenizer'];cfg['replace_characters']={}
    config=out/('inference-'+str(shard)+'.yaml');config.write_text(yaml.safe_dump(cfg));torch.set_num_threads(2)
    model=TTSModel.load_model(config=config,checkpoint=Path(asset['checkpoint']));model.load_training_checkpoint(Path(asset['checkpoint']),use_ema=kind=='ema');model.eos_threshold=d['eos_threshold']
    if any(v.is_floating_point() and not torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('Nonfinite loaded model')
    state=model.get_state_for_audio_prompt(Path(voice['source_path']));results=[];max_tokens=d['max_tokens']
    for item in [i for i in d['inputs'] if i['language']==lang]:
        chunks=split_into_best_sentences(model.flow_lm.conditioner.tokenizer,item['text'],max_tokens,model.pad_with_spaces_for_short_inputs,
            remove_semicolons=model.remove_semicolons,append_terminal_punctuation=model.append_terminal_punctuation,
            capitalize_first_letter=model.capitalize_first_letter,replace_characters=model.replace_characters)
        prepared=[prepare_text_prompt(c,model.pad_with_spaces_for_short_inputs,model.remove_semicolons,
            model.append_terminal_punctuation,model.capitalize_first_letter,model.replace_characters)[0] for c in chunks]
        if words(' '.join(prepared))!=words(item['text']):raise ValueError('Inference changed words or tone marks')
        if d.get('single_call_required') and len(prepared)!=1:raise ValueError('Single-call prompt was split')
        torch.manual_seed(seed);stop=threading.Event();parts=[];total=0;capped=False
        stream=model.generate_audio_stream(state,item['text'],max_tokens=max_tokens,copy_state=True,stop=stop)
        for part in stream:
            part=part.detach().cpu().flatten();room=45*model.sample_rate-total;parts.append(part[:room]);total+=min(room,len(part))
            if total>=45*model.sample_rate:capped=True;stop.set();stream.close();break
        audio=torch.cat(parts).numpy() if parts else np.array([])
        if not len(audio) or not np.isfinite(audio).all() or not np.any(audio):raise ValueError('Invalid generated audio')
        name='audio/'+item['id']+'-'+kind+'-'+str(seed)+'.wav';sf.write(out/name,audio,model.sample_rate,subtype='PCM_16')
        row={'input_id':item['id'],'language':lang,'weights':kind,'seed':seed,'audio':name,'sha256':sha(out/name),
             'seconds':len(audio)/model.sample_rate,'sample_rate':model.sample_rate,'capped':capped,'prepared_chunks':prepared,
             'float_peak':float(np.max(np.abs(audio))),'samples_over_pcm16_range':int(np.sum(np.abs(audio)>1))}
        results.append(row);print(json.dumps({k:row[k] for k in ['input_id','weights','seed','seconds','capped']}),flush=True)
    write(out/('results-'+str(shard)+'.json'),results);(out/('_SUCCESS-'+str(shard))).touch()


def collect(out):
    import numpy as np
    import soundfile as sf
    out=Path(out);d=read(out/'private-metadata.json')
    if sha(out/'private-metadata.json')!=(out/'private-metadata.sha256').read_text():raise ValueError('Metadata changed')
    results=[]
    for i in range(18):
        if not (out/('_SUCCESS-'+str(i))).is_file():raise ValueError('Generation incomplete')
        results.extend(read(out/('results-'+str(i)+'.json')))
    expected={(i['id'],w,s) for i in d['inputs'] for w in WEIGHTS for s in SEEDS}
    if len(results)!=len(expected) or {(r['input_id'],r['weights'],r['seed']) for r in results}!=expected:raise ValueError('Incomplete condition matrix')
    if d.get('single_call_required') and any(len(r['prepared_chunks'])!=1 for r in results):raise ValueError('Single-call coverage failed')
    for row in results+list(d['voices'].values())+list(d['references'].values()):
        if sha(out/row['audio'])!=row['sha256']:raise ValueError('Audio hash changed')
        a,rate=sf.read(out/row['audio'],dtype='float32')
        if not len(a) or not np.isfinite(a).all() or not np.any(a) or rate!=row['sample_rate']:raise ValueError('Corrupt/silent export')
    del d['assets'];d['voices']={l:{k:v for k,v in r.items() if k!='source_path'} for l,r in d['voices'].items()}
    write(out/'metadata.json',d);report=dict(d,metadata_sha256=sha(out/'metadata.json'),results=results,
        generated_outputs=len(results),duration_caps=sum(r['capped'] for r in results),human_review_pending=True,
        single_chunk_outputs=sum(len(r['prepared_chunks'])==1 for r in results))
    write(out/'report.json',report)
    files={'report.json','metadata.json'}|{r['audio'] for r in results+list(d['voices'].values())+list(d['references'].values())}
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):z.write(out/name,name)
    (out/'_SUCCESS').touch();print(json.dumps({'outputs':len(results),'caps':report['duration_caps'],'metadata_sha256':report['metadata_sha256']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--tts-root',type=Path)
    p.add_argument('--mode',choices=['prepare','prepare-single','prepare-20000','generate','collect'],required=True);p.add_argument('--source-out',type=Path)
    p.add_argument('--shard',type=int,choices=range(18));a=p.parse_args()
    if a.mode=='prepare':prepare(a.tts_root,a.out)
    elif a.mode=='prepare-single':prepare_single(a.source_out,a.out)
    elif a.mode=='prepare-20000':prepare_20000(a.source_out,a.out,a.tts_root)
    elif a.mode=='collect':collect(a.out)
    else:
        if a.shard is None:p.error('--shard required')
        generate(a.out,a.shard)
