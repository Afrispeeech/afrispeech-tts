"""Bounded matched Yoruba continuation; an experiment, not certified rate control."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import uuid

from prepare_mms_training_data import sha
from pocket_wandb_logger import write_json

NAME = 'pacing-training-v1'
ARMS = ['control', 'paced']


def timing(row):
    words = row.get('words', [])
    if len(words) < 8 or len(words) != len(row['transcript'].split()):
        return None
    if any(not isinstance(w.get(k), (int, float)) or not math.isfinite(w[k]) for w in words for k in ['start', 'end']):
        return None
    if any(w['end'] <= w['start'] for w in words):
        return None
    if words[0]['start'] < 0 or words[-1]['end'] > row['duration'] + .02:
        return None
    if any(b['start'] < a['end'] - 1e-6 for a, b in zip(words, words[1:])):
        return None
    span = words[-1]['end'] - words[0]['start']
    occupied = sum(w['end'] - w['start'] for w in words)
    if span <= 0 or not .55 <= occupied / span <= 1.001:
        return None
    return {'aligned_word_rate': len(words) / occupied, 'span_word_rate': len(words) / span,
            'words': len(words), 'band': '8-12' if len(words) <= 12 else '13-20' if len(words) <= 20 else '21+'}


def select(rows, speakers):
    import numpy as np
    profiles, groups, fallback = {}, defaultdict(list), defaultdict(list)
    for row in rows:
        item = timing(row)
        if item is None:
            continue
        speaker = speakers.get(row['path'])
        if speaker is None:
            raise ValueError('Training recording has no source speaker provenance')
        profiles[row['path']] = item
        groups[(speaker, item['band'])].append(item['aligned_word_rate'])
        fallback[item['band']].append(item['aligned_word_rate'])
    bounds = {key: np.quantile(values if len(values) >= 30 else fallback[key[1]], [.20, .50]).tolist() for key, values in groups.items()}
    selected = []
    for row in rows:
        item = profiles.get(row['path'])
        if item is None:
            continue
        low, high = bounds[(speakers[row['path']], item['band'])]
        if low <= item['aligned_word_rate'] <= high:
            selected.append(row)
    selected_paths = {r['path'] for r in selected}
    replay = [r for r in rows if r['path'] not in selected_paths]
    replay.sort(key=lambda r: hashlib.sha256(('pacing-replay-v1:' + r['path']).encode()).hexdigest())
    replay = replay[:round(len(selected) * 3 / 7)]
    treatment = selected + replay
    treatment.sort(key=lambda r: hashlib.sha256(('pacing-order-v1:' + r['path']).encode()).hexdigest())
    if len(selected) < 1000 or len(treatment) != len({r['path'] for r in treatment}):
        raise ValueError('Insufficient or repeated treatment rows')
    return treatment, {'eligible_timing_rows': len(profiles), 'paced_candidate_rows': len(selected),
        'replay_rows': len(replay), 'rows': len(treatment),
        'candidate_aligned_word_rate_median': statistics.median(profiles[r['path']]['aligned_word_rate'] for r in selected),
        'eligible_aligned_word_rate_median': statistics.median(v['aligned_word_rate'] for v in profiles.values()),
        'selection': '20th-50th percentile aligned word rate within speaker and length band; global length-band fallback for groups below 30 rows; 30% deterministic original-data replay',
        'limitation': 'CTC duration-based proxy, not human-verified natural pacing or tone correctness; unchanged original recordings and transcripts'}


def prepare(root):
    import yaml
    root = Path(root)
    pilot = json.loads((root / 'pilot-training/plan.json').read_text())
    source = root / 'continuation-10000'
    old = json.loads((source / 'plan.json').read_text())
    if sha(source / 'config.yaml') != old['config_sha256']:
        raise ValueError('Source config changed')
    cfg = yaml.safe_load((source / 'config.yaml').read_text())
    train, valid = Path(cfg['data']['train_jsonl']), Path(cfg['data']['valid_jsonl'])
    if sha(train) != pilot['manifest_sha256']['train'] or sha(valid) != pilot['manifest_sha256']['validation']:
        raise ValueError('Source manifests changed')
    checkpoint, optim = source / 'run/checkpoint_00010000.pt', source / 'run/optim_00010000.pt'
    expected = json.loads((root / 'long-text-validation-v1/metadata.json').read_text())['checkpoint_sha256']
    if sha(checkpoint) != expected or not optim.is_file():
        raise ValueError('Resume assets missing or changed')
    tokenizer = Path(cfg['model_overrides']['flow_lm.lookup_table.tokenizer_path'])
    if sha(tokenizer) != pilot['tokenizer_json_sha256']:
        raise ValueError('Tokenizer changed')
    candidate = root.parents[1] / 'yoruba-candidates/2026-11-24-user-review-v1/manifests/train.jsonl'
    speakers = {row['audio_path']: row['speaker_id'] for row in map(json.loads, candidate.read_text().splitlines())}
    raw_lines = train.read_bytes().splitlines(keepends=True)
    rows = [json.loads(line) for line in raw_lines]
    treatment, report = select(rows, speakers)
    paths = {r['path'] for r in treatment}
    out = root / NAME
    out.mkdir(exist_ok=False)
    selected = out / 'paced-train.jsonl'
    # Copy original JSONL rows verbatim, preserving transcript and alignment fields.
    selected.write_bytes(b''.join(line for row, line in zip(rows, raw_lines) if row['path'] in paths))
    report.update(declared_hours=sum(r['duration'] for r in treatment) / 3600,
                  speakers=len({speakers[r['path']] for r in treatment}), final_test_used=False,
                  source_train_sha256=sha(train), selected_train_sha256=sha(selected),
                  source_candidate_train_sha256=sha(candidate))
    write_json(out / 'selection-report.json', report)
    for arm in ARMS:
        folder = out / arm
        (folder / 'run').mkdir(parents=True)
        for asset in [checkpoint, optim]:
            os.link(asset, folder / 'run' / asset.name)
        config = json.loads(json.dumps(cfg))
        config['data']['train_jsonl'] = str(train if arm == 'control' else selected)
        config['optim'].update(lr=2e-5, schedule='constant')
        config.update(run_dir=str(folder / 'run'), max_steps=11000, valid_freq=250, ckpt_freq=250,
                      log_freq=10, num_ckpt_keep=5)
        path = folder / 'config.yaml'
        path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        plan = {'arm': arm, 'start_step': 10000, 'target_step': 11000, 'learning_rate': 2e-5,
            'config_sha256': sha(path), 'checkpoint_sha256': expected, 'optimizer_sha256': sha(optim),
            'train_sha256': sha(config['data']['train_jsonl']), 'validation_sha256': sha(valid),
            'tokenizer_sha256': sha(tokenizer), 'wandb_run_id': uuid.uuid4().hex[:12],
            'training_rows': len(rows) if arm == 'control' else len(treatment),
            'declared_training_hours': sum(r['duration'] for r in (rows if arm == 'control' else treatment)) / 3600,
            'source_selection_report_sha256': sha(out / 'selection-report.json'),
            'quality_accepted': False, 'rl_enabled': False,
            'final_product': 'one multilingual Yoruba-Igbo-Hausa model; these Yoruba arms are development baselines'}
        write_json(folder / 'plan.json', plan)
    print(json.dumps(report), flush=True)


def worker(root, pocket, arm):
    import torch
    import yaml
    root, pocket = Path(root), Path(pocket)
    out = root / NAME / arm
    plan = json.loads((out / 'plan.json').read_text())
    config = out / 'config.yaml'
    if sha(config) != plan['config_sha256']:
        raise ValueError('Config changed')
    cfg = yaml.safe_load(config.read_text())
    for field, expected in [('train_jsonl', 'train_sha256'), ('valid_jsonl', 'validation_sha256')]:
        if sha(cfg['data'][field]) != plan[expected]:
            raise ValueError('Training/validation manifest changed')
    if sha(cfg['model_overrides']['flow_lm.lookup_table.tokenizer_path']) != plan['tokenizer_sha256']:
        raise ValueError('Tokenizer changed')
    if cfg.get('rl', {}).get('enabled') or cfg.get('refl', {}).get('enabled'):
        raise ValueError('Unexpected reinforcement learning')
    for filename, key in [('checkpoint_00010000.pt', 'checkpoint_sha256'), ('optim_00010000.pt', 'optimizer_sha256')]:
        if sha(out / 'run' / filename) != plan[key]:
            raise ValueError('Starting checkpoint changed')
    os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    sys.path.insert(0, str(pocket))
    os.chdir(pocket)
    import training.train as upstream
    from training.train_utils import lr_at
    original = upstream.setup
    def checked_setup(path):
        run = original(path)
        if run.start_step != 10000 or run.args.max_steps != 11000 or run.ema is None:
            raise ValueError('Unexpected model/EMA resume state')
        values = run.optimizer.state_dict()['state'].values()
        steps = {int(v['step'].item() if isinstance(v['step'], torch.Tensor) else v['step']) for v in values if 'step' in v}
        if steps != {10000} or abs(lr_at(10000, run.args) - 2e-5) > 1e-12:
            raise ValueError('Optimizer step or scheduled learning rate is wrong')
        write_json(out / '_RESUME_VERIFIED', {'step': run.start_step, 'optimizer_steps': sorted(steps), 'learning_rate': 2e-5})
        print('PACING_RESUME_VERIFIED', arm, 10000, 2e-5, flush=True)
        return run
    upstream.setup = checked_setup
    upstream.main(str(config))


def track(root, arm, mode):
    import wandb
    from pocket_wandb_logger import ProgressTail, scalar_event
    root = Path(root)
    out = root / NAME / arm
    plan = json.loads((out / 'plan.json').read_text())
    settings = json.loads((root / 'wandb-settings.json').read_text())
    run = wandb.init(project=settings['project'], entity=settings.get('entity'), id=plan['wandb_run_id'],
        name='yoruba-pacing-' + arm + '-10000-to-11000', mode=mode, dir=str(out), save_code=False,
        settings=wandb.Settings(console='off', disable_code=True, disable_git=True, x_disable_stats=True, init_timeout=30),
        config={k: plan[k] for k in ['arm', 'start_step', 'target_step', 'learning_rate', 'training_rows',
                                   'declared_training_hours', 'config_sha256', 'checkpoint_sha256', 'quality_accepted']})
    run.define_metric('global_step')
    for prefix in ['train', 'validation', 'checkpoint']:
        run.define_metric(prefix + '/*', step_metric='global_step')
    status = {'ready': True, 'mode': mode, 'run_id': plan['wandb_run_id'], 'url': run.url if mode == 'online' else None}
    write_json(out / 'wandb-status.json', status)
    tail = ProgressTail(out / 'run/progress.jsonl')
    seen = set()
    try:
        while True:
            for event in tail.read():
                key = (event.get('type'), event.get('step'))
                item = scalar_event(event)
                if item and key not in seen:
                    run.log(item)
                    seen.add(key)
            if (out / 'training-exit.json').exists():
                code = json.loads((out / 'training-exit.json').read_text())['exit_code']
                run.summary.update({'training_status': 'completed' if code == 0 else 'failed', 'quality_accepted': False})
                break
            time.sleep(1)
    finally:
        run.finish()


def launch(root, pocket, arm, logging_python):
    root = Path(root)
    out = root / NAME / arm
    logs, logger, training, code = [], None, None, 1
    env = os.environ.copy()
    env.pop('WANDB_API_KEY', None)
    for mode in ['online', 'offline']:
        handle = (out / ('wandb-' + mode + '.log')).open('a')
        logs.append(handle)
        logger = subprocess.Popen([str(logging_python), __file__, '--root', str(root), '--arm', arm,
                                   '--mode', 'track', '--tracking-mode', mode], stdout=handle, stderr=subprocess.STDOUT, env=env)
        until = time.monotonic() + 45
        ready = False
        while time.monotonic() < until and logger.poll() is None:
            status = out / 'wandb-status.json'
            if status.exists():
                data = json.loads(status.read_text())
                if data.get('ready') and data['mode'] == mode:
                    ready = True
                    break
            time.sleep(.5)
        if ready:
            break
        logger.terminate()
        logger.wait(timeout=10)
    if not ready:
        raise RuntimeError('W&B could not start online or offline')
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    try:
        training = subprocess.Popen([sys.executable, __file__, '--root', str(root), '--pocket', str(pocket),
                                     '--arm', arm, '--mode', 'worker'], env=env)
        code = training.wait()
        if code == 0:
            steps = [json.loads(line)['step'] for line in (out / 'run/progress.jsonl').read_text().splitlines() if json.loads(line).get('type') == 'train']
            if not steps or max(steps) != 11000:
                code = 1
    finally:
        if training is not None and training.poll() is None:
            training.terminate()
            training.wait(timeout=20)
        write_json(out / 'training-exit.json', {'exit_code': code})
        try:
            logger.wait(timeout=45)
        except subprocess.TimeoutExpired:
            logger.terminate()
            logger.wait(timeout=10)
        for handle in logs:
            handle.close()
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--mode', choices=['prepare', 'worker', 'launch', 'track'], required=True)
    p.add_argument('--pocket', type=Path)
    p.add_argument('--logging-python', type=Path)
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--tracking-mode', choices=['online', 'offline'])
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare(a.root)
    elif a.mode == 'worker':
        worker(a.root, a.pocket, a.arm)
    elif a.mode == 'track':
        track(a.root, a.arm, a.tracking_mode)
    else:
        sys.exit(launch(a.root, a.pocket, a.arm, a.logging_python))
