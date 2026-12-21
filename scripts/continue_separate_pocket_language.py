"""Resume independent Igbo/Hausa pilots to 5,000 with RAW/EMA/optimizer continuity."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import uuid
from prepare_mms_training_data import sha
from pocket_wandb_logger import write_json


def check_config(source, config):
    expected = copy.deepcopy(source)
    expected.update(run_dir=config['run_dir'], max_steps=5000, log_freq=20, valid_freq=500,
                    ckpt_freq=500, num_ckpt_keep=5)
    if source['max_steps'] != 1000 or config != expected:
        raise ValueError('Continuation changed an unapproved training setting or step bound')
    if config.get('rl', {}).get('enabled') or config.get('refl', {}).get('enabled') or config.get('distill_cfg_coef', 0):
        raise ValueError('Only the existing supervised objective is allowed')


def prepare(root, language):
    import yaml
    root = Path(root); old = root / 'pilot-training'; out = root / 'continuation-5000'
    plan = json.loads((old / 'plan.json').read_text())
    verified = json.loads((old / 'verification.json').read_text())
    if plan['language'] != language or not (old / '_VERIFIED').is_file() or verified['step'] != 1000:
        raise ValueError('Wrong-language or unverified source pilot')
    if json.loads((old / 'training-exit.json').read_text())['exit_code'] != 0 or sha(old / 'config.yaml') != plan['config_sha256']:
        raise ValueError('Pilot failed or its configuration changed')
    config = yaml.safe_load((old / 'config.yaml').read_text())
    for split, field in [('train','train_jsonl'),('validation','valid_jsonl')]:
        if sha(config['data'][field]) != plan['manifest_sha256'][split]: raise ValueError('Manifest changed')
    if sha(config['model_overrides']['flow_lm.lookup_table.tokenizer_path']) != plan['tokenizer_json_sha256']:
        raise ValueError('Tokenizer changed')
    if sha(config['model_config']) != plan['teacher_config_sha256']: raise ValueError('Teacher config changed')
    review = root.parent / 'raw-ema-listening-v1'
    report = json.loads((review / 'report.json').read_text())
    if not (review / '_SUCCESS').is_file() or sha(review / 'metadata.json') != report['metadata_sha256']:
        raise ValueError('Frozen 1,000-step review incomplete or changed')
    checkpoint, optimizer = old / 'run/checkpoint_00001000.pt', old / 'run/optim_00001000.pt'
    if sha(checkpoint) != verified['checkpoint_sha256'] or sha(checkpoint) != report['models'][language]['checkpoint_sha256']:
        raise ValueError('Starting checkpoint changed')
    optimizer_hash = sha(optimizer)
    candidate = copy.deepcopy(config)
    candidate.update(run_dir=str(out / 'run'), max_steps=5000, log_freq=20, valid_freq=500, ckpt_freq=500, num_ckpt_keep=5)
    check_config(config, candidate)
    (out / 'run').mkdir(parents=True, exist_ok=False)
    for f in [checkpoint, optimizer]: os.link(f, out / 'run' / f.name)
    path = out / 'config.yaml'; path.write_text(yaml.safe_dump(candidate,allow_unicode=True,sort_keys=False))
    provenance = dict(plan, phase='continuation-1000-to-5000', mode='continuation', start_step=1000, target_step=5000,
        resume_checkpoint_sha256=verified['checkpoint_sha256'], optimizer_sha256=optimizer_hash,
        config_sha256=sha(path), source_plan_sha256=sha(old / 'plan.json'),
        source_config_sha256=sha(old / 'config.yaml'), source_review_metadata_sha256=report['metadata_sha256'],
        wandb_run_id=uuid.uuid4().hex[:12], quality_accepted=False,
        owner_feedback='Both 1,000-step language models still omit words; continue supervised training and compare again',
        initialization='Resume 1,000-step RAW model, EMA and AdamW state; unchanged data, tokenizer, learning rate and objective')
    write_json(out / 'plan.json', provenance); (out / '_SUCCESS').touch()
    print(json.dumps({'language':language,'start_step':1000,'target_step':5000,'wandb_run_id':provenance['wandb_run_id']}),flush=True)


def worker(root, pocket, out):
    import torch
    import yaml
    root, pocket, out = map(Path,(root,pocket,out))
    plan = json.loads((out / 'plan.json').read_text())
    config = yaml.safe_load((out / 'config.yaml').read_text())
    source = root / 'pilot-training'
    if not (out / '_SUCCESS').is_file() or sha(out / 'config.yaml') != plan['config_sha256'] or sha(source / 'config.yaml') != plan['source_config_sha256']:
        raise ValueError('Continuation plan changed')
    check_config(yaml.safe_load((source / 'config.yaml').read_text()),config)
    for split,field in [('train','train_jsonl'),('validation','valid_jsonl')]:
        if sha(config['data'][field]) != plan['manifest_sha256'][split]: raise ValueError('Frozen data changed')
    if sha(config['model_config']) != plan['teacher_config_sha256'] or sha(config['model_overrides']['flow_lm.lookup_table.tokenizer_path']) != plan['tokenizer_json_sha256']:
        raise ValueError('Teacher configuration or tokenizer changed')
    for filename,key in [('checkpoint_00001000.pt','resume_checkpoint_sha256'),('optim_00001000.pt','optimizer_sha256')]:
        if sha(out / 'run' / filename) != plan[key]: raise ValueError('Starting state changed')
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0,str(pocket)); os.chdir(pocket)
    import training.train as upstream
    from training.train_utils import lr_at
    original = upstream.setup
    def checked_setup(path):
        run = original(path)
        if run.start_step != 1000 or run.args.max_steps != 5000 or run.ema is None: raise ValueError('Model/EMA resume bounds are wrong')
        values = run.optimizer.state_dict()['state'].values()
        steps = {int(v['step'].item() if isinstance(v['step'],torch.Tensor) else v['step']) for v in values if 'step' in v}
        if steps != {1000} or abs(lr_at(1000,run.args)-config['optim']['lr'])>1e-12: raise ValueError('Optimizer step or learning rate did not resume')
        write_json(out / '_RESUME_VERIFIED', {'model_step':1000,'optimizer_steps':sorted(steps),'ema_present':True,'learning_rate':config['optim']['lr']})
        print('VERIFIED_SEPARATE_LANGUAGE_RESUME',plan['language'],1000,flush=True)
        return run
    upstream.setup=checked_setup;upstream.main(str(out / 'config.yaml'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--pocket',type=Path)
    p.add_argument('--language',choices=['igbo','hausa']);p.add_argument('--mode',choices=['prepare','launch','worker'],required=True)
    p.add_argument('--output',type=Path);p.add_argument('--logging-python',type=Path)
    a=p.parse_args()
    if a.mode=='prepare': prepare(a.root,a.language)
    elif a.mode=='worker': worker(a.root,a.pocket,a.output)
    else:
        from train_separate_pocket_language import launch
        from verify_pocket_calibration import verify
        out=a.root/'continuation-5000'
        code=launch(a.root,a.pocket,out,a.logging_python,worker_script=Path(__file__).resolve())
        if code==0: print(json.dumps(verify(a.root,stage='continuation-5000',target_step=5000)),flush=True)
        sys.exit(code)
