"""Continue the verified 5000-step model to 10000, preserving raw/EMA/optimizer and W&B logs."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from prepare_mms_training_data import sha
from pocket_wandb_logger import write_json


def prepare(root):
    import yaml
    root = Path(root)
    if not (root / 'WANDB_ENVIRONMENT_READY').exists():raise ValueError('Logging environment is incomplete')
    previous = root / 'continuation-5000'
    provenance = json.loads((previous / 'plan.json').read_text())
    source_config = previous / 'config.yaml'
    if sha(source_config) != provenance['config_sha256']:raise ValueError('Previous configuration changed')
    config = yaml.safe_load(source_config.read_text())
    if config.get('rl', {}).get('enabled') or config.get('refl', {}).get('enabled'):
        raise ValueError('Only supervised continuation is allowed')
    pilot = json.loads((root / 'pilot-training/plan.json').read_text())
    for split, field in [('train', 'train_jsonl'), ('validation', 'valid_jsonl')]:
        if sha(config['data'][field]) != pilot['manifest_sha256'][split]:raise ValueError('Manifest changed')
    if sha(config['model_overrides']['flow_lm.lookup_table.tokenizer_path']) != pilot['tokenizer_json_sha256']:
        raise ValueError('Tokenizer changed')
    review_dir = root / 'continuation-review-5000'
    if not (review_dir / '_SUCCESS').exists():raise ValueError('Checkpoint inference verification is incomplete')
    review = json.loads((review_dir / 'continuation-review.json').read_text())
    checkpoint = previous / 'run/checkpoint_00005000.pt'
    optimizer = previous / 'run/optim_00005000.pt'
    expected = review['variants'][0]['checkpoint_sha256']
    if sha(checkpoint) != expected or not optimizer.is_file():raise ValueError('Resume state missing or changed')
    output = root / 'continuation-10000'
    output.mkdir(exist_ok=False)
    run_dir = output / 'run'
    run_dir.mkdir()
    for source in (checkpoint, optimizer):os.link(source, run_dir / source.name)
    config.update(run_dir=str(run_dir), max_steps=10000, log_freq=20, valid_freq=500, ckpt_freq=500)
    path = output / 'config.yaml'
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    plan = {'start_step': 5000, 'target_step': 10000, 'checkpoint_sha256': expected,
            'optimizer_sha256': sha(optimizer), 'config_sha256': sha(path),
            'source_plan_sha256': sha(previous / 'plan.json'), 'wandb_run_id': uuid.uuid4().hex[:12],
            'owner_feedback': '5000 is better than 1000; 17-word sentence remains too short',
            'quality_accepted': False, 'rl_enabled': False}
    write_json(output / 'plan.json', plan)
    return output


def worker(root, pocket, output):
    import torch
    root, pocket, output = map(Path, (root, pocket, output))
    plan = json.loads((output / 'plan.json').read_text())
    if sha(output / 'config.yaml') != plan['config_sha256']:raise ValueError('Configuration changed')
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(pocket))
    os.chdir(pocket)
    import training.train as upstream
    original = upstream.setup

    def checked_setup(config):
        run = original(config)
        if run.start_step != 5000 or run.args.max_steps != 10000:
            raise ValueError('Unexpected continuation bounds')
        states = run.optimizer.state_dict()['state']
        steps = {int(v['step'].item() if isinstance(v['step'], torch.Tensor) else v['step'])
                 for v in states.values() if 'step' in v}
        if steps != {5000}:raise ValueError('Optimizer did not resume at step 5000')
        write_json(output / '_RESUME_VERIFIED', {'model_step': run.start_step, 'optimizer_steps': sorted(steps)})
        print('VERIFIED_MODEL_AND_OPTIMIZER_RESUME', run.start_step, flush=True)
        return run

    upstream.setup = checked_setup
    upstream.main(str(output / 'config.yaml'))


def launch(root, pocket, logging_python):
    root, pocket = Path(root), Path(pocket)
    output = prepare(root)
    settings_path = root / 'wandb-settings.json'
    settings = json.loads(settings_path.read_text())
    script_dir = Path(__file__).resolve().parent
    handles = []

    def start_logger(mode):
        log = (output / ('wandb-'+mode+'.log')).open('a')
        handles.append(log)
        command = [str(logging_python), str(script_dir / 'pocket_wandb_logger.py'),
                   '--root', str(root), '--output', str(output), '--settings', str(settings_path), '--mode', mode]
        environment = os.environ.copy()
        if settings.get('credential_source') == 'netrc':environment.pop('WANDB_API_KEY', None)
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and process.poll() is None:
            path = output / 'wandb-status.json'
            if path.exists():
                status = json.loads(path.read_text())
                if status.get('ready') and status['mode'] == mode:return process
            time.sleep(.5)
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        return None

    logger = start_logger(settings['mode'])
    if logger is None and settings['mode'] != 'offline':logger = start_logger('offline')
    if logger is None:raise RuntimeError('W&B could not initialize online or offline; training not started')
    code, training = 1, None

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        training = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker',
                    '--root', str(root), '--pocket', str(pocket), '--output', str(output)])
        while training.poll() is None:
            if logger.poll() is not None:
                write_json(output / 'tracking-warning.json', {'wandb_process_exit': logger.returncode,
                           'fallback': 'complete JSONL training logs remain on disk for later synchronization'})
            time.sleep(2)
        code = training.returncode
        if code == 0:
            events = [json.loads(line) for line in (output / 'run/progress.jsonl').read_text().splitlines()]
            if max(e['step'] for e in events if e['type'] == 'train') != 10000:code = 1
    finally:
        if training is not None and training.poll() is None:
            training.terminate()
            try:training.wait(timeout=20)
            except subprocess.TimeoutExpired:training.kill();training.wait()
        write_json(output / 'training-exit.json', {'exit_code': code})
        try:logger.wait(timeout=60)
        except subprocess.TimeoutExpired:logger.terminate();logger.wait(timeout=10)
        for handle in handles:handle.close()
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root', 'pocket'):parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--logging-python', type=Path)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:worker(args.root, args.pocket, args.output)
    else:
        if args.logging_python is None:parser.error('--logging-python is required')
        sys.exit(launch(args.root, args.pocket, args.logging_python))
