"""Private YECS audio QC, multilingual alignment and bounded supervised continuation."""
import argparse, collections, gc, hashlib, json, math, os, random, shutil, subprocess, sys, tarfile, time, uuid
from pathlib import Path
from prepare_yecs_pilot import alignment_word, digest, text_key
from pocket_wandb_logger import write_json, ProgressTail, scalar_event

YOR=Path('/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/pocket-training/2026-12-06-v1')
START_SHA='50956604648e21e9bcd8e25b31097095bb8471e9b0d3b1610a01381dba1a7b98'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def lines(p,items):Path(p).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in items),encoding='utf-8')
def run_state(root,stage_name,**updates):
    state=read(root/'state.json')
    target=state if stage_name=='pilot' else state.setdefault('continuation_20000',{})
    target.update(updates);write_json(root/'state.json',state)
def order(items,seed):return sorted(items,key=lambda r:hashlib.sha256((seed+r['path']).encode()).hexdigest())
def take_hours(items,hours):
    chosen=[];secs=0
    for r in items:
        chosen.append(r);secs+=r['duration']
        if secs>=hours*3600:return chosen
    raise ValueError('Insufficient accepted hours: '+str(secs/3600))

def qc(root):
    import numpy as np, soundfile as sf
    from tokenizers import Tokenizer
    root=Path(root);source=root/'source';source.mkdir(exist_ok=False)
    transfer=read(root/'transfer.json');archive=root/'yecs-pilot-source.tar'
    if digest(archive)!=transfer['sha256']:raise ValueError('Transfer hash mismatch')
    with tarfile.open(archive) as tar:
        members=tar.getmembers();names=set()
        for m in members:
            p=Path(m.name)
            if m.name in names or p.is_absolute() or '..' in p.parts or not m.isfile() or '\\' in m.name:raise ValueError('Unsafe or duplicate tar entry')
            if m.name not in ['selection.jsonl','selection-report.json','quarantine-metadata.jsonl'] and not (m.name.startswith(('audio/train/','audio/val/')) and m.name.endswith('.wav')):raise ValueError('Unexpected archive member')
            names.add(m.name)
        # Python 3.10 on HiPerGator lacks tar's newer extraction filters.
        # Copy only the regular files whose paths were checked above.
        for m in members:
            destination=source/m.name;destination.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(m) as incoming,destination.open('wb') as target:shutil.copyfileobj(incoming,target)
    report=read(source/'selection-report.json')
    if digest(source/'selection.jsonl')!=report['selection_sha256']:raise ValueError('Selection changed')
    if digest(YOR/'tokenizer/tokenizer.json')!=read(YOR/'pacing-training-v1/control/plan.json')['tokenizer_sha256']:raise ValueError('Original tokenizer changed')
    tokenizer=Tokenizer.from_file(str(YOR/'tokenizer/tokenizer.json'));unk=tokenizer.token_to_id('<unk>')
    accepted={'train':[],'val':[]};rejected=[];provenance=[];wave_hashes={};manifest=rows(source/'selection.jsonl')
    for item in sorted(manifest,key=lambda r:0 if r['split']=='val' else 1):
        rec=item['source_record'];split=item['split'];p=source/item['relative_path'];reason=None
        try:
            a,sr=sf.read(p,dtype='float32',always_2d=True);info=sf.info(p)
            if a.shape[1]!=1 or sr!=16000 or info.subtype!='PCM_16':raise ValueError('unexpected_audio_format')
            a=a[:,0];seconds=len(a)/sr
            if not len(a) or not np.isfinite(a).all():raise ValueError('invalid_waveform')
            if abs(seconds-float(rec['duration']))>.05:raise ValueError('duration_mismatch')
            rms=float(np.sqrt(np.mean(a*a)));clip=float(np.mean(np.abs(a)>=.999))
            frames=a[:len(a)//320*320].reshape(-1,320);silence=float(np.mean(np.sqrt(np.mean(frames*frames,axis=1))<.003))
            if rms<.003 or float(np.max(np.abs(a)))<.02 or silence>.85:raise ValueError('silent_or_extremely_quiet')
            if clip>.002:raise ValueError('excessive_clipping')
            key=hashlib.sha256(sr.to_bytes(4,'little')+a.tobytes()).hexdigest()
            if key in wave_hashes:raise ValueError('duplicate_decoded_audio_of_'+wave_hashes[key])
            tokens=tokenizer.encode(rec['prompt'])
            if (unk is not None and unk in tokens.ids) or tokenizer.decode(tokens.ids)!=rec['prompt']:raise ValueError('tokenizer_not_exact')
            wave_hashes[key]=rec['audio_id']
            row={'path':str(p),'duration':seconds,'transcript':rec['prompt']};accepted[split].append(row)
            provenance.append({'path':str(p),'source_id':rec['audio_id'],'speaker_id':rec['speaker_id'],'domain':rec['domain'],'split':split,'source_sha256':digest(p),'decoded_sha256':key,'rms':rms,'clip_fraction':clip,'quiet_frame_fraction':silence})
        except (ValueError,RuntimeError,OSError) as e:reason=str(e)
        if reason:rejected.append({'audio_id':rec['audio_id'],'split':split,'reason':reason})
    for split,items in accepted.items():lines(root/(split+'-clean.jsonl'),items)
    lines(root/'audio-qc-quarantine.jsonl',rejected);lines(root/'source-provenance.jsonl',provenance)
    summary={'accepted':{s:{'rows':len(v),'hours':sum(r['duration'] for r in v)/3600} for s,v in accepted.items()},'quarantine_reasons':dict(collections.Counter(r['reason'] for r in rejected)),
        'source_audio_modified':False,'training_transcripts_modified':False,'test_used':False,'linguistic_quality_accepted':False,'source_selection_sha256':report['selection_sha256'],'source_archive_sha256':transfer['sha256']}
    write_json(root/'audio-qc-report.json',summary)
    if summary['accepted']['train']['hours']<6 or len(accepted['val'])<128:raise ValueError('Insufficient clean data')
    (root/'_QC_SUCCESS').touch();print(json.dumps(summary),flush=True)

def align(root,pocket,shard):
    import torch,torchaudio,soundfile as sf,numpy as np
    root,pocket=Path(root),Path(pocket);sys.path.insert(0,str(pocket))
    from training.dataloader.loader import DataLoader
    from training.dataloader.types import Entry
    if not (root/'_QC_SUCCESS').exists():raise ValueError('Audio QC incomplete')
    asset=read(root/'assets/mms-fa.json')
    if digest(root/'assets/model.pt')!=asset['sha256']:raise ValueError('Alignment weights changed')
    torch.set_num_threads(4);bundle=torchaudio.pipelines.MMS_FA
    model=bundle.get_model(with_star=False,dl_kwargs={'model_dir':str(root/'assets'),'progress':False}).to('cuda').eval()
    tokenize,aligner=bundle.get_tokenizer(),bundle.get_aligner()
    loader=object.__new__(DataLoader);loader.max_voice_prompt_sec=5.;loader.max_duration_sec=12.;loader.rng=random.Random(20261223)
    output=root/'aligned'/str(shard);output.mkdir(parents=True,exist_ok=False)
    selected=[(s,r) for s in ['train','val'] for i,r in enumerate(rows(root/(s+'-clean.jsonl'))) if i%4==shard]
    accepted={'train':[],'val':[]};rejected=[];scores=[]
    for index,(split,row) in enumerate(selected):
        try:
            original=row['transcript'].split();normalized=[alignment_word(w) for w in original]
            if any(w is None for w in normalized):raise ValueError('unrepresentable_alignment_word')
            a,sr=sf.read(row['path'],dtype='float32')
            if sr!=16000 or a.ndim!=1:raise ValueError('alignment_audio_changed')
            with torch.inference_mode():emission,_=model(torch.from_numpy(a)[None].to('cuda'))
            spans=aligner(emission[0].float(),tokenize(normalized))
            ratio=len(a)/sr/emission.shape[1];words=[];confidence=[]
            for word,span in zip(original,spans,strict=True):
                if not span:raise ValueError('word_without_alignment')
                words.append({'word':word,'start':round(span[0].start*ratio,4),'end':round(span[-1].end*ratio,4)})
                confidence.extend(float(p.score) for p in span)
            score=float(np.mean(confidence));end=0
            if not math.isfinite(score) or score<.01:raise ValueError('very_low_alignment_confidence')
            for w in words:
                if w['start']<end or w['end']<=w['start'] or w['end']>row['duration']+.02:raise ValueError('invalid_alignment_bounds')
                end=w['end']
            result=dict(row,words=words)
            if loader._choose_cut(Entry(**result)) is None:raise ValueError('no_safe_word_cut')
            accepted[split].append(result);scores.append(score)
        except (ValueError,RuntimeError) as e:
            if 'out of memory' in str(e).lower():raise
            rejected.append({'path':row['path'],'split':split,'reason':str(e)})
        if index%100==0:print('ALIGN',shard,index,len(selected),len(accepted['train'])+len(accepted['val']),flush=True)
        # Calibration gate before committing to the full shard.
        if index==63 and len(accepted['train'])+len(accepted['val'])<48:raise ValueError('Multilingual alignment calibration failed; do not train')
    for split,items in accepted.items():lines(output/(split+'.jsonl'),items)
    lines(output/'quarantine.jsonl',rejected)
    write_json(output/'report.json',{'inputs':len(selected),'accepted':{s:len(v) for s,v in accepted.items()},'rejected':len(rejected),'mean_span_confidence':float(np.mean(scores)),'model_sha256':asset['sha256'],
        'source_manifest_sha256':{s:digest(root/(s+'-clean.jsonl')) for s in accepted},'alignment_text_only':'Latin lower-case, decomposed combining marks removed for timing; training words/transcript unchanged','linguistic_quality_accepted':False})
    (output/'_SUCCESS').touch()

def configure(root):
    import yaml
    root=Path(root);train=[];valid=[];coverage=[]
    for i in range(4):
        p=root/'aligned'/str(i)
        if not (p/'_SUCCESS').is_file():raise ValueError('Alignment shard incomplete')
        report=read(p/'report.json')
        for s in ['train','val']:
            if report['source_manifest_sha256'][s]!=digest(root/(s+'-clean.jsonl')):raise ValueError('Clean manifest changed')
        train+=rows(p/'train.jsonl');valid+=rows(p/'val.jsonl');coverage+=rows(p/'quarantine.jsonl')
    inputs=rows(root/'train-clean.jsonl')+rows(root/'val-clean.jsonl')
    allrows=train+valid+coverage
    if len(allrows)!=len(inputs) or {r['path'] for r in allrows}!={r['path'] for r in inputs} or len({r['path'] for r in allrows})!=len(inputs):raise ValueError('Alignment coverage mismatch')
    originals={r['path']:r for r in inputs}
    for r in train+valid:
        if r['transcript']!=originals[r['path']]['transcript'] or [w['word'] for w in r['words']]!=r['transcript'].split():raise ValueError('Aligned transcript changed')
    if len(valid)<128:raise ValueError('Insufficient code-switch validation')
    source=YOR/'pacing-training-v1/control';oldplan=read(source/'plan.json');cfg=yaml.safe_load((source/'config.yaml').read_text())
    if digest(source/'config.yaml')!=oldplan['config_sha256']:raise ValueError('Original config changed')
    if digest(cfg['data']['train_jsonl'])!=oldplan['train_sha256'] or digest(cfg['data']['valid_jsonl'])!=oldplan['validation_sha256']:raise ValueError('Original replay source changed')
    oldvalid=rows(cfg['data']['valid_jsonl']);blocked={text_key(r['transcript']) for r in valid+oldvalid}
    historical_overlap=[r for r in train if text_key(r['transcript']) in blocked]
    lines(root/'historical-validation-text-exclusions.jsonl',historical_overlap)
    train=take_hours(order([r for r in train if text_key(r['transcript']) not in blocked],'codeswitch-final-v1'),6)
    replay=take_hours(order([r for r in rows(cfg['data']['train_jsonl']) if text_key(r['transcript']) not in blocked],'yoruba-replay-v1'),2)
    if any(text_key(r['transcript']) in blocked for r in train+replay):raise ValueError('Training validation text overlap')
    if digest(source/'run/checkpoint_00011000.pt')!=START_SHA or read(source/'training-exit.json')['exit_code']!=0:raise ValueError('Invalid original checkpoint')
    stage=root/'pilot';(stage/'run').mkdir(parents=True,exist_ok=False)
    for name in ['checkpoint_00011000.pt','optim_00011000.pt']:os.link(source/'run'/name,stage/'run'/name)
    for s,items in [('train',order(train+replay,'train-interleave-v1')),('validation',order(valid+oldvalid,'valid-interleave-v1'))]:lines(stage/(s+'.jsonl'),items)
    lines(stage/'codeswitch-validation.jsonl',valid);lines(stage/'monolingual-validation.jsonl',oldvalid)
    cfg.update(run_dir=str(stage/'run'),reset_text_embedding=False,max_steps=12000,valid_freq=250,ckpt_freq=250,log_freq=10,num_ckpt_keep=5,num_valid_batches=30,seed=20261223)
    cfg['data'].update(train_jsonl=str(stage/'train.jsonl'),valid_jsonl=str(stage/'validation.jsonl'),final_punct_dropout=0.)
    cfg['optim'].update(lr=2e-5,schedule='constant')
    (stage/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    plan={'start_step':11000,'target_step':12000,'additional_steps':1000,'learning_rate':2e-5,'seed':20261223,'config_sha256':digest(stage/'config.yaml'),'checkpoint_sha256':START_SHA,'optimizer_sha256':digest(stage/'run/optim_00011000.pt'),
        'tokenizer_sha256':digest(cfg['model_overrides']['flow_lm.lookup_table.tokenizer_path']),'manifest_sha256':{s:digest(stage/(s+'.jsonl')) for s in ['train','validation']},
        'codeswitch_hours':sum(r['duration'] for r in train)/3600,'replay_hours':sum(r['duration'] for r in replay)/3600,'training_rows':len(train)+len(replay),'code_switch_validation_rows':len(valid),'monolingual_validation_rows':len(oldvalid),
        'wandb_run_id':uuid.uuid4().hex[:12],'quality_accepted':False,'rl_enabled':False,'test_used':False,'word_tone_text_modified':False,
        'sampling':'Supervised bilingual adaptation plus monolingual replay; no individual YECS speaker target or cloning demo','final_punctuation_dropout':0.,'validation_scope':'Mixed objective over held-out code-switching and original Yoruba; not directly comparable to previous monolingual-only validation loss'}
    write_json(stage/'plan.json',plan);(stage/'_READY').touch()
    state=read(root/'state.json');state.update(status='prepared; training dependency released',final_plan=plan,alignment_status='all four shards completed');write_json(root/'state.json',state)
    print(json.dumps(plan),flush=True)

def worker(root,pocket,stage_name='pilot'):
    import yaml,torch
    root,pocket=Path(root),Path(pocket);stage=root/stage_name;plan=read(stage/'plan.json');cfg=yaml.safe_load((stage/'config.yaml').read_text())
    start,target=plan['start_step'],plan['target_step']
    if (stage_name,start,target) not in [('pilot',11000,12000),('continuation-20000',12000,20000)]:raise ValueError('Unsupported run bounds')
    if stage_name=='continuation-20000':
        from continue_yecs_pilot import validate_plan
        validate_plan(root)
    if not (stage/'_READY').is_file() or digest(stage/'config.yaml')!=plan['config_sha256']:raise ValueError('Pilot config changed')
    for s,k in [('train','train_jsonl'),('validation','valid_jsonl')]:
        if digest(cfg['data'][k])!=plan['manifest_sha256'][s]:raise ValueError('Manifest changed')
    for n,k in [('checkpoint_%08d.pt'%start,'checkpoint_sha256'),('optim_%08d.pt'%start,'optimizer_sha256')]:
        if digest(stage/'run'/n)!=plan[k]:raise ValueError('Initial state changed')
    if digest(cfg['model_overrides']['flow_lm.lookup_table.tokenizer_path'])!=plan['tokenizer_sha256']:raise ValueError('Tokenizer changed')
    if cfg.get('rl',{}).get('enabled') or cfg.get('refl',{}).get('enabled') or cfg['reset_text_embedding']:raise ValueError('Unexpected objective or embedding reset')
    sys.path.insert(0,str(pocket));os.chdir(pocket)
    import training.train as upstream
    from training.train_utils import lr_at
    original=upstream.setup
    def checked(path):
        run=original(path)
        steps={int(v['step'].item() if isinstance(v['step'],torch.Tensor) else v['step']) for v in run.optimizer.state_dict()['state'].values() if 'step' in v}
        if run.start_step!=start or run.args.max_steps!=target or run.ema is None or steps!={start} or abs(lr_at(start,run.args)-plan['learning_rate'])>1e-12:raise ValueError('Resume model, optimizer, EMA or LR differs from plan')
        write_json(stage/'_RESUME_VERIFIED',{'step':run.start_step,'optimizer_steps':sorted(steps),'learning_rate':2e-5})
        run_state(root,stage_name,status='training_running',resume_verified=True,start_step=start,target_step=target)
        return run
    upstream.setup=checked;upstream.main(str(stage/'config.yaml'))

def track(root,mode,stage_name='pilot'):
    import wandb
    root=Path(root);stage=root/stage_name;plan=read(stage/'plan.json');settings=read(YOR/'wandb-settings.json')
    run=wandb.init(project=settings['project'],entity=settings.get('entity'),id=plan['wandb_run_id'],name='yoruba-yecs-%d-to-%d'%(plan['start_step'],plan['target_step']),mode=mode,dir=str(stage),save_code=False,
        settings=wandb.Settings(console='off',disable_code=True,disable_git=True,x_disable_stats=True,init_timeout=30),config=plan)
    run.define_metric('global_step')
    for p in ['train','validation','checkpoint']:run.define_metric(p+'/*',step_metric='global_step')
    write_json(stage/'wandb-status.json',{'ready':True,'mode':mode,'run_id':plan['wandb_run_id'],'url':run.url if mode=='online' else None})
    tail=ProgressTail(stage/'run/progress.jsonl');seen=set()
    try:
        while True:
            for e in tail.read():
                key=(e.get('type'),e.get('step'));event=scalar_event(e)
                if event and key not in seen:run.log(event);seen.add(key)
            if (stage/'training-exit.json').exists():run.summary.update({'training_status':'completed' if read(stage/'training-exit.json')['exit_code']==0 else 'failed','quality_accepted':False});break
            time.sleep(1)
    finally:run.finish()

def launch(root,pocket,logging_python,stage_name='pilot'):
    root=Path(root);stage=root/stage_name;env=os.environ.copy();env.pop('WANDB_API_KEY',None)
    target_step=read(stage/'plan.json')['target_step']
    logger=None;handles=[];ready=False
    for mode in ['online','offline']:
        f=(stage/('wandb-'+mode+'.log')).open('a');handles.append(f)
        logger=subprocess.Popen([str(logging_python),__file__,'--root',str(root),'--stage',stage_name,'--mode','track','--tracking-mode',mode],env=env,stdout=f,stderr=subprocess.STDOUT)
        until=time.monotonic()+45
        while time.monotonic()<until and logger.poll() is None:
            p=stage/'wandb-status.json'
            if p.exists() and read(p).get('ready') and read(p)['mode']==mode:ready=True;break
            time.sleep(.5)
        if ready:break
        logger.terminate();logger.wait(timeout=10)
    if not ready:raise ValueError('Logging unavailable online and offline')
    code=1;process=None
    try:
        process=subprocess.Popen([sys.executable,__file__,'--root',str(root),'--stage',stage_name,'--pocket',str(pocket),'--mode','worker'],env=env)
        tail=ProgressTail(stage/'run/progress.jsonl')
        while process.poll() is None:
            for e in tail.read():scalar_event(e) # stop the run if monitored scalars become nonfinite
            if logger.poll() is not None:raise RuntimeError('Scalar logger stopped unexpectedly')
            time.sleep(2)
        code=process.returncode
        if code==0:
            from verify_pocket_calibration import verify
            # Reuse the established checkpoint/optimizer and inference reload verifier.
            (root/'tokenizer').mkdir(exist_ok=True)
            shutil.copyfile(YOR/'teacher-local.yaml',root/'teacher-local.yaml');shutil.copyfile(YOR/'tokenizer/tokenizer.json',root/'tokenizer/tokenizer.json')
            try:verify(root,stage_name,target_step)
            except Exception:
                code=1
                raise
    finally:
        if process is not None and process.poll() is None:process.terminate();process.wait(timeout=30)
        write_json(stage/'training-exit.json',{'exit_code':code})
        run_state(root,stage_name,status='completed_verified' if code==0 else 'training_failed',training_exit_code=code)
        try:logger.wait(timeout=45)
        except subprocess.TimeoutExpired:logger.terminate();logger.wait(timeout=10)
        for f in handles:f.close()
    return code

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=['qc','align','configure','worker','track','launch'],required=True);p.add_argument('--pocket',type=Path);p.add_argument('--shard',type=int,choices=range(4));p.add_argument('--logging-python',type=Path);p.add_argument('--tracking-mode',choices=['online','offline']);p.add_argument('--stage',choices=['pilot','continuation-20000'],default='pilot');a=p.parse_args()
    if a.mode=='qc':qc(a.root)
    elif a.mode=='align':align(a.root,a.pocket,a.shard)
    elif a.mode=='configure':configure(a.root)
    elif a.mode=='worker':worker(a.root,a.pocket,a.stage)
    elif a.mode=='track':track(a.root,a.tracking_mode,a.stage)
    else:sys.exit(launch(a.root,a.pocket,a.logging_python,a.stage))
