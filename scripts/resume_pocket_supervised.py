"""Resume the verified Yoruba pilot to 5000 steps in an isolated output directory."""
import argparse
import json
import os
from pathlib import Path
import sys

from prepare_mms_training_data import sha


def resume(root, pocket):
    import yaml
    root, pocket = Path(root), Path(pocket)
    old = root / 'pilot-training'
    plan = json.loads((old / 'plan.json').read_text())
    diagnostics = root / 'diagnostics-v1'
    if not (diagnostics / '_SUCCESS').exists():raise ValueError('Diagnostics must finish first')
    report = json.loads((diagnostics / 'diagnostics.json').read_text())
    counts = report['crop_audit']['counts']
    if counts['decoded_crops'] != 60 or counts['finite_crops'] != 60:
        raise ValueError('Crop decoding checks failed')
    if counts['cuts_inside_aligned_word'] or counts['target_end_before_last_word']:
        raise ValueError('Investigate crop geometry before continuing')
    if report['test_set_used_for_tuning'] or len(report['results']) != 60:
        raise ValueError('Incomplete or contaminated development comparisons')
    config_path = old / 'config.yaml'
    if sha(config_path) != plan['config_sha256']:raise ValueError('Original configuration changed')
    config = yaml.safe_load(config_path.read_text())
    if config.get('rl', {}).get('enabled') or config.get('refl', {}).get('enabled'):
        raise ValueError('Only supervised continuation is authorized')
    for split, field in [('train', 'train_jsonl'), ('validation', 'valid_jsonl')]:
        if sha(config['data'][field]) != plan['manifest_sha256'][split]:raise ValueError('Manifest changed')
    if sha(config['model_overrides']['flow_lm.lookup_table.tokenizer_path']) != plan['tokenizer_json_sha256']:
        raise ValueError('Tokenizer changed')
    checkpoint = old / 'run/checkpoint_00001000.pt'
    optimizer = old / 'run/optim_00001000.pt'
    expected = next(v['checkpoint_sha256'] for v in report['variants'] if v['step'] == 1000)
    if sha(checkpoint) != expected or not optimizer.is_file():raise ValueError('Resume state missing or changed')
    output = root / 'continuation-5000'
    output.mkdir(exist_ok=False)
    run_dir = output / 'run'
    run_dir.mkdir()
    # Upstream writes new checkpoint names atomically; these input hardlinks are
    # never modified in place. Cleanup of links in this run preserves originals.
    for source in (checkpoint, optimizer):os.link(source, run_dir / source.name)
    config.update(run_dir=str(run_dir), max_steps=5000, log_freq=20, valid_freq=500, ckpt_freq=500)
    target_config = output / 'config.yaml'
    target_config.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    provenance = {'start_step': 1000, 'target_step': 5000, 'checkpoint_sha256': expected,
                  'optimizer_sha256': sha(optimizer), 'config_sha256': sha(target_config),
                  'original_plan_sha256': sha(old / 'plan.json'), 'diagnostics_sha256': sha(diagnostics / 'diagnostics.json'),
                  'linguistic_quality_established': False, 'rl_enabled': False,
                  'purpose': 'bounded supervised continuation; compare raw and EMA before selecting a model'}
    (output / 'plan.json').write_text(json.dumps(provenance, indent=2))
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(pocket))
    os.chdir(pocket)
    import torch
    import training.train as upstream
    original_setup = upstream.setup

    def checked_setup(path):
        run = original_setup(path)
        if run.start_step != 1000:raise ValueError('Training did not resume from step 1000')
        states = run.optimizer.state_dict()['state']
        steps = {int(value['step'].item() if isinstance(value['step'], torch.Tensor) else value['step'])
                 for value in states.values() if 'step' in value}
        if steps != {1000}:raise ValueError('Optimizer did not resume at step 1000')
        if run.args.max_steps != 5000:raise ValueError('Unexpected continuation bound')
        (output / '_RESUME_VERIFIED').write_text(json.dumps({'model_step': run.start_step, 'optimizer_steps': sorted(steps)}))
        print('VERIFIED_MODEL_AND_OPTIMIZER_RESUME', run.start_step, flush=True)
        return run

    upstream.setup = checked_setup
    upstream.main(str(target_config))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pocket', type=Path, required=True)
    args = parser.parse_args()
    resume(args.root, args.pocket)
