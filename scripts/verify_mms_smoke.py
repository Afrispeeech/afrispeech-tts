#!/usr/bin/env python3
"""Verify saved experimental weights and synthesize a private before/after smoke sample."""
import argparse
import json
import math
from pathlib import Path
import sys

from prepare_mms_training_data import sha


def verify(runtime, trained, config, original_generator, output):
    runtime, trained, config, original_generator, output = map(Path,
        (runtime, trained, config, original_generator, output))
    if not (runtime / '_SUCCESS').exists():
        raise ValueError('Runtime preparation is incomplete')
    preparation = json.loads((runtime / 'report.json').read_text(encoding='utf-8'))
    settings = json.loads(config.read_text(encoding='utf-8'))
    if sha(original_generator / 'model.safetensors') != preparation['generator_sha256']:
        raise ValueError('Original baseline weights changed')
    metrics = [json.loads(line) for line in (trained / 'technical-metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    if not metrics or not any(r['metrics'] for r in metrics):
        raise ValueError('No training metrics were captured')
    if any(not math.isfinite(v) for row in metrics for v in row['metrics'].values()):
        raise ValueError('Nonfinite logged loss or metric')
    checkpoint = trained / ('checkpoint-' + str(settings['max_steps']))
    if not checkpoint.is_dir():
        raise ValueError('Expected final training-state checkpoint is missing')
    sys.path.insert(0, preparation['trainer_build'])
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import VitsModel, VitsTokenizer
    from utils.modeling_vits_training import VitsModelForPreTraining
    torch.set_num_threads(2)
    model, info = VitsModelForPreTraining.from_pretrained(str(trained), local_files_only=True, output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info.get('mismatched_keys'):
        raise ValueError('Saved training model failed exact reload')
    for key, value in model.state_dict().items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError('Nonfinite saved weight: ' + key)
    del model
    after, info = VitsModel.from_pretrained(str(trained), local_files_only=True, output_loading_info=True)
    if info['missing_keys'] or any(not key.startswith('discriminator.') for key in info['unexpected_keys']):
        raise ValueError('Saved generator cannot be extracted cleanly')
    before = VitsModel.from_pretrained(str(original_generator), local_files_only=True)
    before_state = before.state_dict()
    changed = sum(not torch.equal(before_state[key], value) for key, value in after.state_dict().items())
    if not changed:
        raise ValueError('No generator parameter tensor changed during smoke training')
    tokenizer = VitsTokenizer.from_pretrained(str(trained), local_files_only=True)
    text = settings['full_generation_sample_text']
    inputs = tokenizer(text, return_tensors='pt')
    output.mkdir(parents=True, exist_ok=False)
    audio_results = {}
    for name, current in [('before', before), ('after', after)]:
        current.eval()
        torch.manual_seed(settings['seed'])
        with torch.inference_mode():
            audio = current(**inputs).waveform.squeeze().cpu().numpy()
        if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError('Invalid reloaded inference waveform: ' + name)
        sf.write(output / (name + '.wav'), audio, current.config.sampling_rate, subtype='FLOAT')
        audio_results[name] = {'sample_rate': current.config.sampling_rate,
                               'duration_sec': len(audio) / current.config.sampling_rate,
                               'peak': float(np.max(np.abs(audio))), 'file_sha256': sha(output / (name + '.wav'))}
    export = output / 'inference-checkpoint'
    after.save_pretrained(export)
    tokenizer.save_pretrained(export)
    result = {'purpose': 'technical_smoke_only', 'configured_steps': settings['max_steps'],
              'max_logged_step': max(row['step'] or 0 for row in metrics), 'logged_metric_events': len(metrics),
              'finite_logged_metrics': True, 'finite_saved_weights': True, 'training_checkpoint_present': str(checkpoint),
              'final_training_model_reload': 'passed', 'inference_model_reload': 'passed',
              'changed_generator_parameter_tensors': changed, 'audio': audio_results,
              'original_generator_sha256': preparation['generator_sha256'],
              'linguistic_review': 'pending', 'tone_improvement_established': False,
              'optimizer_resume_tested': False, 'release_ready': False}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'trained', 'config', 'original-generator', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.runtime, args.trained, args.config, args.original_generator, args.output), indent=2))
