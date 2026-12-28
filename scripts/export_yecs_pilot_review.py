"""Render the frozen Yoruba 11k/12k study with the established single-call path."""
import argparse,copy,json,shutil,zipfile
from pathlib import Path
import export_codeswitch_listening as engine
from prepare_mms_training_data import sha

ARMS=['baseline','pilot']
PLAN_SHA='2082e21434c1033642facf7d5999f81f437e5812c540f70968167abc64f91667'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def prepare(root,out):
    import numpy as np,soundfile as sf
    from tokenizers import Tokenizer
    root,out=Path(root),Path(out)
    if sha(root/'evaluation-plan.json')!=PLAN_SHA:raise ValueError('Frozen evaluation plan changed')
    plan=read(root/'evaluation-plan.json');verified=read(root/'pilot/verification.json')
    if not (root/'pilot/_VERIFIED').is_file() or read(root/'pilot/training-exit.json')['exit_code']!=0 or verified['step']!=12000:raise ValueError('Pilot is not verified complete')
    if not all(verified[k] for k in ['finite_training_and_validation_metrics','finite_model_ema_optimizer','exported_model_reloaded']):raise ValueError('Pilot failed integrity checks')
    baseline=plan['baseline_assets'];assets={a:copy.deepcopy(baseline) for a in ARMS};assets['pilot']['checkpoint']=plan['pilot_checkpoint']
    models={'baseline':dict(plan['baseline_model'],label='Original Yoruba · 11,000 steps'),'pilot':dict(plan['baseline_model'],step=12000,label='YECS pilot · 12,000 steps',checkpoint_sha256=verified['checkpoint_sha256'],variant='6h YECS code-switching plus 2h Yoruba replay; 1000 additional supervised steps')}
    for arm,asset in assets.items():
        for k,h in [('checkpoint','checkpoint_sha256'),('tokenizer','tokenizer_sha256'),('teacher','teacher_config_sha256')]:
            if sha(asset[k])!=models[arm][h]:raise ValueError('Model asset changed: '+arm+' '+k)
    pilot_plan=read(root/'pilot/plan.json')
    models['pilot'].update(validation_manifest_sha256=pilot_plan['manifest_sha256']['validation'],training_manifest_sha256=pilot_plan['manifest_sha256']['train'])
    voice=plan['voice']
    if sha(voice['source_path'])!=voice['source_sha256']:raise ValueError('Shared voice changed')
    (out/'audio').mkdir(parents=True,exist_ok=False)
    def reference(path,name):
        a,sr=sf.read(path,dtype='float32');dest=out/'audio'/name
        if not len(a) or not np.isfinite(a).all() or not np.any(a):raise ValueError('Invalid source recording')
        subtype=sf.info(path).subtype
        sf.write(dest,a,sr,subtype=subtype if subtype in ['PCM_16','PCM_24','PCM_32'] else 'FLOAT')
        back,rate=sf.read(dest,dtype='float32')
        if rate!=sr or not np.array_equal(a,back):raise ValueError('Reference export changed samples')
        return {'audio':'audio/'+name,'sha256':sha(dest),'source_sha256':sha(path),'seconds':len(a)/sr,'sample_rate':sr}
    voice_public=reference(voice['source_path'],'shared-voice.wav');voice_private=dict(voice_public,source_path=voice['source_path'])
    selection={r['source_record']['file_name']:r['source_record'] for r in map(json.loads,(root/'source/selection.jsonl').read_text().splitlines())}
    validation={r['path']:r for name in ['codeswitch-validation.jsonl','monolingual-validation.jsonl'] for r in map(json.loads,(root/'pilot'/name).read_text().splitlines())}
    training_texts={r['transcript'] for r in map(json.loads,(root/'pilot/train.jsonl').read_text().splitlines())}
    tokenizer=Tokenizer.from_file(baseline['tokenizer']);unk=tokenizer.token_to_id('<unk>');prompts=[];inputs=[];refs={}
    for row in plan['inputs']:
        if row['path'] not in validation or validation[row['path']]['transcript']!=row['transcript'] or row['transcript'] in training_texts:raise ValueError('Evaluation input is not held out')
        text=row['transcript'];tokens=tokenizer.encode(text)
        if tokenizer.decode(tokens.ids)!=text or (unk is not None and unk in tokens.ids):raise ValueError('Tokenizer changed input')
        pid=row['input_id'];refs[pid]=reference(row['path'],pid+'-reference.wav')
        item={'id':pid,'scope':row['scope'],'text':text,'word_count':len(text.split()),'reference_id':pid,'exact_tokenizer_roundtrip':True,'unknown_tokens':0}
        if row['scope']=='codeswitch':
            source=selection[Path(row['path']).name]
            if source['prompt']!=text:raise ValueError('YECS source text changed')
            import ast
            tags=ast.literal_eval(source['language_tags']);words=text.split()
            if len(tags)!=len(words):raise ValueError('Word language mapping mismatch')
            item['word_languages']=[t['language'] for t in tags]
        else:item['word_languages']=['yo']*len(text.split())
        prompts.append(item)
        for arm in ARMS:inputs.append(dict(item,id=arm+'-'+pid,prompt_id=pid,language=arm))
    d={'pack_id':'yoruba-yecs-11000-12000-v1','models':models,'assets':assets,'voices':{a:voice_private for a in ARMS},'references':refs,'prompts':prompts,'inputs':inputs,'arms':ARMS,'seeds':plan['seeds'],'weights':plan['weights'],
       'eos_threshold':plan['eos_threshold'],'duration_cap_seconds':plan['duration_cap_seconds'],'max_tokens':plan['max_tokens'],'single_call_required':True,'generation_mode':'one full-prompt generation call; exactly one prepared chunk required',
       'frozen_evaluation_plan_sha256':PLAN_SHA,'scope':'8 recorded held-out YECS within-sentence code-switch prompts and 8 held-out Yoruba controls; prompt-length coverage is limited to this frozen pilot set',
       'voice_is_yecs_contributor':False,'human_review_pending':True,'quality_accepted':False,'final_test_used':False,'linguistic_quality_established':False,'source_audio_modified':False,
       'attribution':{'codeswitch':'YECS, LyngualLabs, NOODL-1.0; publisher conditions apply','yoruba':'NaijaVoices, CC BY-NC-SA 4.0'},'comparison_limitations':'Unblinded checkpoint comparison; source speakers differ from the shared synthesis voice. Listening ratings are not established automatic word/tone accuracy.'}
    if len(prompts)!=16 or len(inputs)!=32:raise ValueError('Unexpected frozen study size')
    write(out/'private-metadata.json',d);(out/'private-metadata.sha256').write_text(sha(out/'private-metadata.json'))
    print(json.dumps({'prompts':16,'expected_outputs':192,'models':models}),flush=True)
def generate(out,shard):
    engine.LANGUAGES=ARMS
    engine.generate(out,shard)
def collect(out):
    import numpy as np,soundfile as sf
    out=Path(out);d=read(out/'private-metadata.json')
    if sha(out/'private-metadata.json')!=(out/'private-metadata.sha256').read_text():raise ValueError('Metadata changed')
    results=[]
    for shard in range(12):
        if not (out/('_SUCCESS-'+str(shard))).is_file():raise ValueError('Incomplete generation')
        results+=read(out/('results-'+str(shard)+'.json'))
    expected={(i['id'],w,s) for i in d['inputs'] for w in d['weights'] for s in d['seeds']}
    if len(results)!=192 or {(r['input_id'],r['weights'],r['seed']) for r in results}!=expected or any(len(r['prepared_chunks'])!=1 for r in results):raise ValueError('Incomplete single-call matrix')
    index={i['id']:i for i in d['inputs']}
    for r in results:r.update(arm=r['language'],prompt_id=index[r['input_id']]['prompt_id'],step=d['models'][r['language']]['step'])
    files=set()
    for r in results+list(d['references'].values())+list(d['voices'].values()):
        if sha(out/r['audio'])!=r['sha256']:raise ValueError('Audio hash changed')
        a,sr=sf.read(out/r['audio'],dtype='float32')
        if not len(a) or not np.isfinite(a).all() or not np.any(a) or sr!=r['sample_rate']:raise ValueError('Invalid audio')
        files.add(r['audio'])
    pilot_plan=read(out.parent/'pilot/plan.json')
    d['models']['pilot'].update(validation_manifest_sha256=pilot_plan['manifest_sha256']['validation'],training_manifest_sha256=pilot_plan['manifest_sha256']['train'])
    d['pilot_training_plan_sha256']=sha(out.parent/'pilot/plan.json');d['generation_metadata_sha256']=sha(out/'private-metadata.json')
    del d['assets'];d['voices']={a:{k:v for k,v in r.items() if k!='source_path'} for a,r in d['voices'].items()}
    write(out/'metadata.json',d);report=dict(d,metadata_sha256=sha(out/'metadata.json'),results=results,generated_outputs=192,single_chunk_outputs=192,duration_caps=sum(r['capped'] for r in results))
    write(out/'report.json',report)
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files|{'metadata.json','report.json'}):z.write(out/name,name)
    (out/'_SUCCESS').touch();print(json.dumps({'outputs':192,'caps':report['duration_caps'],'metadata_sha256':report['metadata_sha256'],'zip_bytes':out.with_suffix('.zip').stat().st_size}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['prepare','generate','collect'],required=True);p.add_argument('--shard',type=int,choices=range(12));a=p.parse_args()
    if a.mode=='prepare':prepare(a.root,a.out)
    elif a.mode=='generate':generate(a.out,a.shard)
    else:collect(a.out)
