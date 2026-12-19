#!/usr/bin/env python3
"""Verify finite supervised calibration state and reload its exported inference model."""
import argparse
import gc
import json
import math
from pathlib import Path

from prepare_mms_training_data import sha


def verify(root, stage='calibration-training', target_step=50):
    import torch
    import yaml
    from pocket_tts import TTSModel

    root = Path(root)
    plan = root / stage
    run = plan / 'run'
    torch.set_num_threads(2)
    events = [json.loads(line) for line in (run / 'progress.jsonl').read_text().splitlines()]
    trained = [event for event in events if event['type'] == 'train']
    validated = [event for event in events if event['type'] == 'valid']
    if not trained or max(event['step'] for event in trained) != target_step or not any(event['step'] == target_step for event in validated):
        raise ValueError('Training did not reach its expected step with validation')
    for event in trained + validated:
        for value in event['metrics'].values():
            if not math.isfinite(value):
                raise ValueError('Nonfinite calibration metric')
        if event['type'] == 'train' and not math.isfinite(event['grad_norm']):
            raise ValueError('Nonfinite calibration gradient')

    def check_tensors(value):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError('Nonfinite checkpoint tensor')
        elif isinstance(value, dict):
            for item in value.values():check_tensors(item)
        elif isinstance(value, (tuple, list)):
            for item in value:check_tensors(item)

    checkpoint = run / ('checkpoint_%08d.pt' % target_step)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload['step'] != target_step or not payload['model'] or not payload['ema']:
        raise ValueError('Incomplete checkpoint')
    check_tensors(payload)
    del payload
    gc.collect()
    optimizer = run / ('optim_%08d.pt' % target_step)
    payload = torch.load(optimizer, map_location='cpu', weights_only=True)
    if not payload['optimizer']['state']:
        raise ValueError('Missing optimizer state')
    check_tensors(payload)
    del payload
    gc.collect()
    config = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    config['weights_path'] = str(run / 'model.safetensors')
    config['weights_path_without_voice_cloning'] = None
    config['flow_lm']['lookup_table']['tokenizer_path'] = str(root / 'tokenizer/tokenizer.json')
    config['replace_characters'] = {}
    inference_config = plan / 'inference-local.yaml'
    inference_config.write_text(yaml.safe_dump(config))
    model = TTSModel.load_model(config=str(inference_config))
    check_tensors(model.state_dict())
    report = {'step': target_step, 'stage': stage, 'finite_training_and_validation_metrics': True,
              'finite_model_ema_optimizer': True, 'exported_model_reloaded': True,
              'checkpoint_sha256': sha(checkpoint), 'export_sha256': sha(run / 'model.safetensors'),
              'linguistic_quality_established': False, 'rl_enabled': False}
    (plan / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    (plan / '_VERIFIED').touch()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
