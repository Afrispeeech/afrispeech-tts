"""Independent new-language pilots with real alignments, reload gates and scalar-only W&B."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
from configure_pocket_training import configure
from prepare_mms_training_data import sha
from pocket_wandb_logger import ProgressTail, scalar_event, write_json

CODES = {'igbo': 'ibo', 'hausa': 'hau'}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def valid_timing(row):
    if [w['word'] for w in row['words']] != row['transcript'].split():
        raise ValueError('Aligned transcript changed')
    last = -1.0
    for word in row['words']:
        start, end = word['start'], word['end']
        if start is None and end is None and not any(c.isalnum() for c in word['word']):
            continue
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in [start, end]):
            raise ValueError('Missing or nonfinite word timing')
        if start < last or start < 0 or end <= start or end > row['duration'] + .12:
            raise ValueError('Invalid word timing')
        last = start


def check_group(directory, source, language):
    report = json.loads((directory / 'report.json').read_text())
    if not (directory / '_SUCCESS').is_file() or report['target_lang'] != CODES[language] or report['input_manifest_sha256'] != sha(source):
        raise ValueError('Incomplete or wrong-language alignment group')
    accepted, rejected = rows(directory / 'aligned.jsonl'), rows(directory / 'quarantined.jsonl')
    expected = {r['path']: r for r in rows(source)}
    seen = set()
    for row in accepted + rejected:
        if row['path'] not in expected or row['path'] in seen: raise ValueError('Unknown/duplicate aligned path')
        seen.add(row['path'])
    for row in accepted:
        if row['transcript'] != expected[row['path']]['transcript'] or row['duration'] != expected[row['path']]['duration']:
            raise ValueError('Source transcript or duration changed')
        valid_timing(row)
    if len(accepted) != report['accepted_rows'] or len(rejected) != report['quarantined_rows'] or len(seen) != report['input_rows']:
        raise ValueError('Alignment accounting mismatch')
    return accepted, rejected, report


def prepare(root, source_stage, pocket, language, phase):
    root, source_stage, pocket = map(Path, (root, source_stage, pocket))
    token = json.loads((root / 'tokenizer/report.json').read_text())
    if token['language'] != language: raise ValueError('Wrong tokenizer language')
    if phase == 'calibration':
        source = source_stage / 'alignment-inputs' / language / 'calibration.jsonl'
        original_dir = source_stage / 'alignment-calibration' / language
        accepted, rejected, original_report = check_group(original_dir, source, language)
        if len(accepted) + len(rejected) != len(rows(source)): raise ValueError('Calibration source coverage incomplete')
        split_by_path = {r['path']: r['source_split'] for r in json.loads((source.parent / 'calibration-lineage.json').read_text())}
        work = root / 'calibration-inputs'
        work.mkdir(exist_ok=False)
        for name in ['baseline', 'tokenizer']:
            (work / name).symlink_to(root / name, target_is_directory=True)
        (work / 'teacher-local.yaml').symlink_to(root / 'teacher-local.yaml')
        (work / 'data').mkdir()
        for split in ['train', 'validation']:
            inputs = [r for r in rows(source) if split_by_path[r['path']] == split]
            a = [r for r in accepted if split_by_path[r['path']] == split]
            q = [r for r in rejected if split_by_path[r['path']] == split]
            target = work / ('alignment-calibration-' + split)
            target.mkdir()
            manifest = work / 'data' / (split + '-unaligned.jsonl')
            for path, values in [(manifest, inputs), (target / 'aligned.jsonl', a), (target / 'quarantined.jsonl', q)]:
                path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in values), encoding='utf-8')
            derived = dict(original_report, input_rows=len(inputs), accepted_rows=len(a), quarantined_rows=len(q),
                           input_manifest_sha256=sha(manifest), derived_from_report_sha256=sha(original_dir / 'report.json'),
                           scope='split-preserving subset of real completed calibration; timestamps copied unchanged')
            write_json(target / 'report.json', derived)
            (target / '_SUCCESS').touch()
        config_root, out, mode = work, root / 'calibration-training', 'calibration'
    else:
        for split, groups in [('train', [root / 'aligned-shards' / ('shard-' + str(i)) for i in range(4)]),
                              ('validation', [root / 'aligned-validation'])]:
            for directory in groups:
                check_group(directory, root / 'data' / (split + '-unaligned.jsonl'), language)
        config_root, out, mode = root, root / 'pilot-training', 'pilot'
    plan = configure(config_root, pocket, out, mode)
    import yaml
    teacher = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    assets = json.loads((root / 'pocket-assets.json').read_text())
    weights = next(a for a in assets['artifacts'] if a['field'] == 'weights_path')
    if teacher['weights_path'] != weights['local_path'] or sha(weights['local_path']) != weights['sha256']:
        raise ValueError('Pretrained teacher weights changed')
    plan.update(language=language, phase=phase, purpose='separate supervised ' + language + ' adaptation',
                wandb_run_id=uuid.uuid4().hex[:12], teacher_config_sha256=sha(root / 'teacher-local.yaml'),
                pretrained_weights_sha256=weights['sha256'], pretrained_weights_path=weights['local_path'],
                start_step=0, target_step=50 if phase == 'calibration' else 1000, quality_accepted=False,
                final_test_used=False, initialization='original pretrained Pocket; reset text embeddings; fresh optimizer')
    write_json(out / 'plan.json', plan)
    return out


def worker(pocket, out):
    import yaml
    from run_pocket_supervised import run
    plan = json.loads((out / 'plan.json').read_text())
    cfg = yaml.safe_load((out / 'config.yaml').read_text())
    if sha(cfg['model_config']) != plan['teacher_config_sha256'] or sha(plan['pretrained_weights_path']) != plan['pretrained_weights_sha256']:
        raise ValueError('Teacher assets changed after plan creation')
    run(pocket, out)


def track(root, out, mode):
    import wandb
    plan = json.loads((out / 'plan.json').read_text())
    settings = json.loads((root / 'wandb-settings.json').read_text())
    run = wandb.init(project=settings['project'], entity=settings.get('entity'), id=plan['wandb_run_id'],
        name=plan['language'] + '-pocket-' + plan['phase'], mode=mode, dir=str(out), save_code=False,
        settings=wandb.Settings(console='off', disable_code=True, disable_git=True, x_disable_stats=True, init_timeout=30),
        config={k: plan[k] for k in ['language', 'phase', 'start_step', 'target_step', 'data', 'config_sha256',
                                    'pretrained_weights_sha256', 'tokenizer_json_sha256', 'quality_accepted', 'initialization',
                                    'resume_checkpoint_sha256', 'optimizer_sha256'] if k in plan})
    run.define_metric('global_step')
    for prefix in ['train', 'validation', 'checkpoint']: run.define_metric(prefix + '/*', step_metric='global_step')
    status = {'ready': True, 'mode': mode, 'run_id': plan['wandb_run_id'], 'url': run.url if mode == 'online' else None}
    write_json(out / 'wandb-status.json', status)
    tail, seen = ProgressTail(out / 'run/progress.jsonl'), set()
    try:
        while True:
            for event in tail.read():
                identity = (event.get('type'), event.get('step'))
                item = scalar_event(event)
                if item and identity not in seen:
                    run.log(item); seen.add(identity)
            terminal = out / 'training-exit.json'
            if terminal.exists():
                # Read any final complete JSONL lines before closing the tracker.
                for event in tail.read():
                    identity = (event.get('type'), event.get('step')); item = scalar_event(event)
                    if item and identity not in seen: run.log(item); seen.add(identity)
                code = json.loads(terminal.read_text())['exit_code']
                run.summary.update({'training_status': 'completed' if code == 0 else 'failed', 'quality_accepted': False})
                break
            time.sleep(1)
    finally:
        run.finish()


def launch(root, pocket, out, logging_python, worker_script=None):
    env = os.environ.copy(); env.pop('WANDB_API_KEY', None)
    handles, training, logger, code = [], None, None, 1
    ready = False
    for mode in ['online', 'offline']:
        handle = (out / ('wandb-' + mode + '.log')).open('a'); handles.append(handle)
        logger = subprocess.Popen([str(logging_python), __file__, '--root', str(root), '--mode', 'track',
            '--output', str(out), '--tracking-mode', mode], stdout=handle, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 50
        while time.monotonic() < deadline and logger.poll() is None:
            status = out / 'wandb-status.json'
            if status.exists() and json.loads(status.read_text()).get('mode') == mode:
                ready = True; break
            time.sleep(.5)
        if ready: break
        if logger.poll() is None: logger.terminate(); logger.wait(timeout=10)
    if not ready: raise RuntimeError('Neither online nor local W&B tracking could initialize')
    def stop(signum, frame): raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    try:
        training = subprocess.Popen([sys.executable, str(worker_script or __file__), '--root', str(root), '--pocket', str(pocket),
            '--mode', 'worker', '--output', str(out)], env=env)
        worker_code = training.wait()
        code = worker_code if worker_code else 1
        if worker_code == 0:
            plan = json.loads((out / 'plan.json').read_text())
            events = rows(out / 'run/progress.jsonl')
            if max(e['step'] for e in events if e['type'] == 'train') != plan['target_step']:
                raise ValueError('Training did not reach the planned final step')
            for e in events:
                if e.get('type') in ['train', 'valid']: scalar_event(e)
            code = 0
    finally:
        if training is not None and training.poll() is None: training.terminate(); training.wait(timeout=20)
        write_json(out / 'training-exit.json', {'exit_code': code})
        try: logger.wait(timeout=45)
        except subprocess.TimeoutExpired: logger.terminate(); logger.wait(timeout=10)
        for handle in handles: handle.close()
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pocket', type=Path)
    p.add_argument('--source-stage', type=Path)
    p.add_argument('--language', choices=CODES)
    p.add_argument('--mode', choices=['calibration', 'pilot', 'worker', 'track'], required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--logging-python', type=Path)
    p.add_argument('--tracking-mode', choices=['online', 'offline'])
    a = p.parse_args()
    if a.mode == 'worker': worker(a.pocket, a.output)
    elif a.mode == 'track': track(a.root, a.output, a.tracking_mode)
    else:
        out = prepare(a.root, a.source_stage, a.pocket, a.language, a.mode)
        code = launch(a.root, a.pocket, out, a.logging_python)
        if code == 0:
            from verify_pocket_calibration import verify
            print(json.dumps(verify(a.root, stage='calibration-training' if a.mode == 'calibration' else 'pilot-training',
                                    target_step=50 if a.mode == 'calibration' else 1000)), flush=True)
        sys.exit(code)
