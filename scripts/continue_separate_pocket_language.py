"""Bounded independent Igbo/Hausa continuation with RAW/EMA/optimizer continuity."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import uuid
from prepare_mms_training_data import sha
from pocket_wandb_logger import write_json

TRANSITIONS = {5000: 1000, 10000: 5000, 20000: 10000}


def check_config(source, config, target_step=5000):
    if target_step not in TRANSITIONS: raise ValueError('Unsupported continuation target')
    start_step = TRANSITIONS[target_step]
    expected = copy.deepcopy(source)
    expected.update(run_dir=config['run_dir'], max_steps=target_step, log_freq=20, valid_freq=500,
                    ckpt_freq=500, num_ckpt_keep=5)
    if source['max_steps'] != start_step or config != expected:
        raise ValueError('Continuation changed an unapproved training setting or step bound')
    if config.get('rl', {}).get('enabled') or config.get('refl', {}).get('enabled') or config.get('distill_cfg_coef', 0):
        raise ValueError('Only the existing supervised objective is allowed')


def prepare(root, language, target_step=5000):
    import yaml
    if target_step not in TRANSITIONS: raise ValueError('Unsupported continuation target')
    start_step = TRANSITIONS[target_step]
    root = Path(root); old = root / ('pilot-training' if start_step == 1000 else 'continuation-'+str(start_step)); out = root / ('continuation-' + str(target_step))
    plan = json.loads((old / 'plan.json').read_text())
    verified = json.loads((old / 'verification.json').read_text())
    if plan['language'] != language or not (old / '_VERIFIED').is_file() or verified['step'] != start_step:
        raise ValueError('Wrong-language or unverified source pilot')
    if json.loads((old / 'training-exit.json').read_text())['exit_code'] != 0 or sha(old / 'config.yaml') != plan['config_sha256']:
        raise ValueError('Pilot failed or its configuration changed')
    config = yaml.safe_load((old / 'config.yaml').read_text())
    for split, field in [('train','train_jsonl'),('validation','valid_jsonl')]:
        if sha(config['data'][field]) != plan['manifest_sha256'][split]: raise ValueError('Manifest changed')
    if sha(config['model_overrides']['flow_lm.lookup_table.tokenizer_path']) != plan['tokenizer_json_sha256']:
        raise ValueError('Tokenizer changed')
    if sha(config['model_config']) != plan['teacher_config_sha256']: raise ValueError('Teacher config changed')
    review = root.parent / ('raw-ema-listening-v1' if start_step == 1000 else 'raw-ema-%d-review-v1' % start_step)
    report = json.loads((review / 'report.json').read_text())
    if not (review / '_SUCCESS').is_file() or sha(review / 'metadata.json') != report['metadata_sha256']:
        raise ValueError('Frozen source review incomplete or changed')
    checkpoint, optimizer = old / 'run' / ('checkpoint_%08d.pt' % start_step), old / 'run' / ('optim_%08d.pt' % start_step)
    if sha(checkpoint) != verified['checkpoint_sha256'] or sha(checkpoint) != report['models'][language]['checkpoint_sha256']:
        raise ValueError('Starting checkpoint changed')
    optimizer_hash = sha(optimizer)
    candidate = copy.deepcopy(config)
    candidate.update(run_dir=str(out / 'run'), max_steps=target_step, log_freq=20, valid_freq=500, ckpt_freq=500, num_ckpt_keep=5)
    check_config(config, candidate, target_step)
    (out / 'run').mkdir(parents=True, exist_ok=False)
    for f in [checkpoint, optimizer]: os.link(f, out / 'run' / f.name)
    path = out / 'config.yaml'; path.write_text(yaml.safe_dump(candidate,allow_unicode=True,sort_keys=False))
    provenance = dict(plan, phase='continuation-%d-to-%d' % (start_step,target_step), mode='continuation', start_step=start_step, target_step=target_step,
        resume_checkpoint_sha256=verified['checkpoint_sha256'], optimizer_sha256=optimizer_hash,
        config_sha256=sha(path), source_plan_sha256=sha(old / 'plan.json'),
        source_config_sha256=sha(old / 'config.yaml'), source_review_metadata_sha256=report['metadata_sha256'],
        wandb_run_id=uuid.uuid4().hex[:12], quality_accepted=False,
        owner_feedback=('Both 1,000-step language models still omit words' if start_step == 1000 else '{:,} is better, but some words are still missing'.format(start_step))+'; continue supervised training and compare again',
        initialization='Resume %d-step RAW model, EMA and AdamW state; unchanged data, tokenizer, learning rate and objective' % start_step)
    write_json(out / 'plan.json', provenance); (out / '_SUCCESS').touch()
    print(json.dumps({'language':language,'start_step':start_step,'target_step':target_step,'wandb_run_id':provenance['wandb_run_id']}),flush=True)


def worker(root, pocket, out):
    import torch
    import yaml
    root, pocket, out = map(Path,(root,pocket,out))
    plan = json.loads((out / 'plan.json').read_text())
    config = yaml.safe_load((out / 'config.yaml').read_text())
    start_step, target_step = plan['start_step'], plan['target_step']
    if TRANSITIONS.get(target_step) != start_step: raise ValueError('Unexpected resume bounds')
    source = root / ('pilot-training' if start_step == 1000 else 'continuation-'+str(start_step))
    if not (out / '_SUCCESS').is_file() or sha(out / 'config.yaml') != plan['config_sha256'] or sha(source / 'config.yaml') != plan['source_config_sha256']:
        raise ValueError('Continuation plan changed')
    check_config(yaml.safe_load((source / 'config.yaml').read_text()),config,target_step)
    for split,field in [('train','train_jsonl'),('validation','valid_jsonl')]:
        if sha(config['data'][field]) != plan['manifest_sha256'][split]: raise ValueError('Frozen data changed')
    if sha(config['model_config']) != plan['teacher_config_sha256'] or sha(config['model_overrides']['flow_lm.lookup_table.tokenizer_path']) != plan['tokenizer_json_sha256']:
        raise ValueError('Teacher configuration or tokenizer changed')
    for filename,key in [('checkpoint_%08d.pt' % start_step,'resume_checkpoint_sha256'),('optim_%08d.pt' % start_step,'optimizer_sha256')]:
        if sha(out / 'run' / filename) != plan[key]: raise ValueError('Starting state changed')
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0,str(pocket)); os.chdir(pocket)
    import training.train as upstream
    from training.train_utils import lr_at
    original = upstream.setup
    def checked_setup(path):
        run = original(path)
        if run.start_step != start_step or run.args.max_steps != target_step or run.ema is None: raise ValueError('Model/EMA resume bounds are wrong')
        values = run.optimizer.state_dict()['state'].values()
        steps = {int(v['step'].item() if isinstance(v['step'],torch.Tensor) else v['step']) for v in values if 'step' in v}
        if steps != {start_step} or abs(lr_at(start_step,run.args)-config['optim']['lr'])>1e-12: raise ValueError('Optimizer step or learning rate did not resume')
        write_json(out / '_RESUME_VERIFIED', {'model_step':start_step,'optimizer_steps':sorted(steps),'ema_present':True,'learning_rate':config['optim']['lr']})
        print('VERIFIED_SEPARATE_LANGUAGE_RESUME',plan['language'],start_step,flush=True)
        return run
    upstream.setup=checked_setup;upstream.main(str(out / 'config.yaml'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--pocket',type=Path)
    p.add_argument('--language',choices=['igbo','hausa']);p.add_argument('--mode',choices=['prepare','launch','worker'],required=True)
    p.add_argument('--output',type=Path);p.add_argument('--logging-python',type=Path)
    p.add_argument('--target-step',type=int,choices=sorted(TRANSITIONS),default=5000)
    a=p.parse_args()
    if a.mode=='prepare': prepare(a.root,a.language,a.target_step)
    elif a.mode=='worker': worker(a.root,a.pocket,a.output)
    else:
        from train_separate_pocket_language import launch
        from verify_pocket_calibration import verify
        stage='continuation-'+str(a.target_step);out=a.root/stage
        code=launch(a.root,a.pocket,out,a.logging_python,worker_script=Path(__file__).resolve())
        if code==0: print(json.dumps(verify(a.root,stage=stage,target_step=a.target_step)),flush=True)
        sys.exit(code)
