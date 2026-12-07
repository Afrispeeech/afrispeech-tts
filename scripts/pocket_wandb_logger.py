"""Track scalar Pocket JSONL events in an isolated W&B process; never upload text/audio/code."""
import argparse
import json
import math
from pathlib import Path
import time


METRICS = {'flow_diag', 'flow_distill', 'flow_loss', 'eos_loss', 'loss'}
TRAIN_FIELDS = {'lr', 'grad_norm', 'it_s', 'rss_gib', 'child_rss_gib'}


def scalar_event(event):
    kind, step = event.get('type'), event.get('step')
    if kind not in ('train', 'valid', 'checkpoint') or type(step) is not int or step < 0:
        return None
    prefix = 'validation' if kind == 'valid' else kind
    result = {'global_step': step}
    if kind == 'checkpoint':
        result['checkpoint/saved_step'] = step
    else:
        for key in METRICS:
            value = event.get('metrics', {}).get(key)
            if type(value) in (int, float):result[prefix + '/' + key] = value
        if kind == 'train':
            for key in TRAIN_FIELDS:
                value = event.get(key)
                if type(value) in (int, float):result['train/' + key] = value
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError('Nonfinite training scalar')
    return result if len(result) > 1 else None


class ProgressTail:
    def __init__(self, path):
        self.path, self.offset, self.pending = Path(path), 0, b''

    def read(self):
        if not self.path.exists():return []
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            self.pending += stream.read()
            self.offset = stream.tell()
        lines = self.pending.split(b'\n')
        self.pending = lines.pop()
        return [json.loads(line) for line in lines if line.strip()]


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def track(root, output, settings_path, mode, status_name='wandb-status.json'):
    import wandb
    root, output = Path(root), Path(output)
    options = json.loads(Path(settings_path).read_text())
    plan = json.loads((output / 'plan.json').read_text())
    directory = output / 'wandb'
    directory.mkdir(exist_ok=True)
    run = wandb.init(project=options['project'], entity=options.get('entity'),
        id=plan['wandb_run_id'], name='yoruba-pocket-5000-to-10000',
        mode=mode, dir=str(directory), save_code=False,
        **({'resume': 'allow'} if mode == 'online' else {}),
        settings=wandb.Settings(console='off', disable_code=True, disable_git=True, init_timeout=30,
                               x_disable_stats=status_name == 'wandb-cloud-status.json'),
        config={'language': 'yor', 'training_type': 'supervised', 'start_step': 5000,
            'target_step': 10000, 'batch_size': 8, 'gradient_accumulation': 8,
            'learning_rate': 2e-4, 'ema_decay': .999, 'rl_enabled': False,
            'training_rows': 90393, 'declared_training_hours': 99.45238333334547,
            'config_sha256': plan['config_sha256'], 'checkpoint_sha256': plan['checkpoint_sha256'],
            'metric_scope': 'training objectives and duration diagnostics; not validated word/tone accuracy'})
    run.define_metric('global_step')
    for namespace in ('train', 'validation', 'checkpoint', 'development'):
        run.define_metric(namespace + '/*', step_metric='global_step')
    run.summary.update({'quality_accepted': False, 'owner_reports_5000_better_than_1000': True,
                        'long_sentence_omissions_unresolved': True, 'training_status': 'running'})
    status = {'ready': True, 'mode': mode, 'run_id': plan['wandb_run_id'],
              'url': run.url if mode == 'online' else None, 'history_events': 0, 'latest_step': 0}
    seen = set()

    def emit(event):
        item = scalar_event(event)
        identity = (event.get('type'), event.get('step'))
        if item is None or identity in seen:return
        run.log(item)
        seen.add(identity)
        status['history_events'] += 1
        status['latest_step'] = max(status['latest_step'], event['step'])

    # Scalar diagnostics only: duration is not a word-coverage or tone metric.
    old = json.loads((root / 'diagnostics-v1/diagnostics.json').read_text())
    new = json.loads((root / 'continuation-review-5000/continuation-review.json').read_text())
    prompt = max(old['prompts'], key=lambda row: row['word_count'])
    for step, report in ((1000, old), (5000, new)):
        item = {'global_step': step, 'development/long_prompt/written_words': prompt['word_count'],
                'development/long_prompt/reference_seconds': prompt['reference_seconds']}
        for kind in ('raw', 'ema'):
            row = next(r for r in report['results'] if r['variant'] == str(step)+'-'+kind+'-eos4' and r['prompt_id'] == prompt['id'])
            item['development/long_prompt/'+kind+'_generated_seconds'] = row['seconds']
            item['development/long_prompt/'+kind+'_duration_ratio'] = row['seconds']/prompt['reference_seconds']
        run.log(item)
    for folder in ('pilot-training', 'continuation-5000'):
        for event in ProgressTail(root / folder / 'run/progress.jsonl').read():emit(event)
    status_path = output / status_name
    write_json(status_path, status)
    tail = ProgressTail(output / 'run/progress.jsonl')
    exit_code = 1
    try:
        while True:
            for event in tail.read():emit(event)
            write_json(status_path, status)
            terminal = output / 'training-exit.json'
            if terminal.exists():
                exit_code = json.loads(terminal.read_text())['exit_code']
                for event in tail.read():emit(event)
                break
            time.sleep(1)
        run.summary.update({'training_status': 'completed' if exit_code == 0 else 'failed',
                            'last_logged_step': status['latest_step']})
    finally:
        run.finish(exit_code=exit_code)
        status.update(finished=True, training_exit_code=exit_code)
        write_json(status_path, status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root', 'output', 'settings'):parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--mode', choices=['online', 'offline'], required=True)
    parser.add_argument('--status-name', choices=['wandb-status.json', 'wandb-cloud-status.json'], default='wandb-status.json')
    args = parser.parse_args()
    track(args.root, args.output, args.settings, args.mode, args.status_name)
