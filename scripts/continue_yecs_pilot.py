"""Resume the accepted 12k YECS pilot to 20k with unchanged data and objective."""
import argparse,copy,json,os,uuid
from pathlib import Path
from prepare_yecs_pilot import digest
from pocket_wandb_logger import write_json

SOURCE_SHA='a0df677e294af13c10fe98e79891b7935257b9c6e01661c9713aee6bb3732670'
def read(p):return json.loads(Path(p).read_text())
def check_config(source,candidate):
    expected=copy.deepcopy(source)
    expected.update(run_dir=candidate['run_dir'],max_steps=20000,log_freq=20,valid_freq=500,ckpt_freq=500,num_ckpt_keep=5)
    if source['max_steps']!=12000 or candidate!=expected:raise ValueError('Unapproved training setting change')
    if candidate.get('rl',{}).get('enabled') or candidate.get('refl',{}).get('enabled') or candidate.get('reset_text_embedding'):raise ValueError('Continuation must preserve the supervised objective and embeddings')
def validate_plan(root):
    import yaml
    root=Path(root);old=root/'pilot';out=root/'continuation-20000';plan=read(out/'plan.json')
    if digest(old/'plan.json')!=plan['source_plan_sha256'] or digest(old/'config.yaml')!=plan['source_config_sha256'] or digest(out/'config.yaml')!=plan['config_sha256']:raise ValueError('Source or continuation plan changed')
    cfg=yaml.safe_load((out/'config.yaml').read_text());check_config(yaml.safe_load((old/'config.yaml').read_text()),cfg)
    for s,k in [('train','train_jsonl'),('validation','valid_jsonl')]:
        if digest(cfg['data'][k])!=plan['manifest_sha256'][s]:raise ValueError('Frozen data changed')
    if digest(cfg['model_config'])!=plan['teacher_config_sha256'] or digest(cfg['model_overrides']['flow_lm.lookup_table.tokenizer_path'])!=plan['tokenizer_sha256']:raise ValueError('Teacher or tokenizer changed')
    if not (old/'_VERIFIED').is_file() or read(old/'training-exit.json')['exit_code']!=0 or read(old/'verification.json')['checkpoint_sha256']!=SOURCE_SHA:raise ValueError('Source pilot unverified')
    return plan
def prepare(root):
    import yaml
    root=Path(root);old=root/'pilot';out=root/'continuation-20000';plan=read(old/'plan.json');verified=read(old/'verification.json')
    if not (old/'_VERIFIED').is_file() or read(old/'training-exit.json')['exit_code']!=0 or verified['step']!=12000 or verified['checkpoint_sha256']!=SOURCE_SHA:raise ValueError('Invalid source pilot')
    if digest(old/'config.yaml')!=plan['config_sha256']:raise ValueError('Source config changed')
    cfg=yaml.safe_load((old/'config.yaml').read_text())
    for s,k in [('train','train_jsonl'),('validation','valid_jsonl')]:
        if digest(cfg['data'][k])!=plan['manifest_sha256'][s]:raise ValueError('Source data changed')
    if digest(cfg['model_overrides']['flow_lm.lookup_table.tokenizer_path'])!=plan['tokenizer_sha256']:raise ValueError('Tokenizer changed')
    review=root/'listening-review-v1';report=read(review/'report.json')
    if not (review/'_SUCCESS').is_file() or digest(review/'metadata.json')!=report['metadata_sha256'] or report['models']['pilot']['checkpoint_sha256']!=SOURCE_SHA:raise ValueError('Source listening pack changed')
    checkpoint=old/'run/checkpoint_00012000.pt';optimizer=old/'run/optim_00012000.pt'
    if digest(checkpoint)!=SOURCE_SHA:raise ValueError('Starting checkpoint changed')
    candidate=copy.deepcopy(cfg);candidate.update(run_dir=str(out/'run'),max_steps=20000,log_freq=20,valid_freq=500,ckpt_freq=500,num_ckpt_keep=5);check_config(cfg,candidate)
    (out/'run').mkdir(parents=True,exist_ok=False)
    for f in [checkpoint,optimizer]:os.link(f,out/'run'/f.name)
    path=out/'config.yaml';path.write_text(yaml.safe_dump(candidate,allow_unicode=True,sort_keys=False))
    new=dict(plan,start_step=12000,target_step=20000,additional_steps=8000,checkpoint_sha256=SOURCE_SHA,optimizer_sha256=digest(optimizer),teacher_config_sha256=digest(cfg['model_config']),
        source_plan_sha256=digest(old/'plan.json'),source_config_sha256=digest(old/'config.yaml'),source_review_metadata_sha256=report['metadata_sha256'],config_sha256=digest(path),wandb_run_id=uuid.uuid4().hex[:12],
        owner_feedback='12,000 is better, but some words are still missing; continue to 20,000 and compare RAW/EMA',quality_accepted=False,initialization='Resume 12000-step RAW model, EMA and AdamW state; unchanged training data and settings')
    write_json(out/'plan.json',new);validate_plan(root);(out/'_READY').touch()
    state=read(root/'state.json');state['continuation_20000']=dict(status='prepared',plan=new);write_json(root/'state.json',state)
    print(json.dumps({'start_step':12000,'target_step':20000,'codeswitch_hours':new['codeswitch_hours'],'replay_hours':new['replay_hours'],'wandb_run_id':new['wandb_run_id']}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();prepare(a.root)
