#!/usr/bin/env python3
"""Build a separate pinned trainer and prepare local MMS training initialization."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_mms_training_data import prepare, sha

REVISION = '6f3f51f4d667f5c3eef89484d151ffd39d2c2b89'


def prepare_runtime(trainer_source, build_dir, generator, discriminator_info, pilot, output, audio_root):
    trainer_source, build_dir, generator, discriminator_info, pilot, output = map(Path,
        (trainer_source, build_dir, generator, discriminator_info, pilot, output))
    revision = subprocess.run(['git', '-C', str(trainer_source), 'rev-parse', 'HEAD'],
                              check=True, capture_output=True, text=True).stdout.strip()
    if revision != REVISION:
        raise ValueError('Trainer revision differs from the pinned implementation')
    origin = json.loads(discriminator_info.read_text(encoding='utf-8'))
    if sha(origin['local_path']) != origin['sha256']:
        raise ValueError('Discriminator download hash mismatch')
    generator_hash = sha(generator / 'model.safetensors')
    build_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(trainer_source, build_dir, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    alignment = build_dir / 'monotonic_align'
    (alignment / 'monotonic_align').mkdir(exist_ok=True)
    subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'], cwd=str(alignment), check=True)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    sys.path.insert(0, str(build_dir))
    import torch
    from monotonic_align import maximum_path
    values, mask = torch.zeros(1, 4, 2), torch.ones(1, 4, 2)
    path = maximum_path(values, mask)
    if path.shape != values.shape or not torch.equal(path.sum(dim=2), torch.ones(1, 4)):
        raise ValueError('Compiled monotonic alignment smoke test failed')
    output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('afrispeech_convert_mms', build_dir / 'convert_original_discriminator_checkpoint.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    converted = output / 'converted-mms-yor'
    module.convert_checkpoint(language_code=None, pytorch_dump_folder_path=str(converted),
                              checkpoint_path=origin['local_path'], generator_checkpoint_path=str(generator))
    from transformers import VitsModel
    from utils.modeling_vits_training import VitsModelForPreTraining
    model, info = VitsModelForPreTraining.from_pretrained(str(converted), local_files_only=True, output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info.get('mismatched_keys'):
        raise ValueError('Converted training checkpoint does not reload cleanly')
    original = VitsModel.from_pretrained(str(generator), local_files_only=True)
    state = model.state_dict()
    if any(key not in state or not torch.equal(value, state[key]) for key, value in original.state_dict().items()):
        raise ValueError('Conversion changed generator parameters')
    if model.config.sampling_rate != 16000:
        raise ValueError('Unexpected Yoruba checkpoint sample rate')
    del model, original, state
    data = prepare(pilot, output / 'training-data', audio_root, technical_smoke_only=True)
    if sha(generator / 'model.safetensors') != generator_hash:
        raise ValueError('Original generator checkpoint changed')
    report = {'trainer_revision': revision, 'trainer_build': str(build_dir),
              'generator_revision_directory': generator.resolve().name, 'generator_sha256': generator_hash,
              'discriminator_source': origin, 'converted_checkpoint': str(converted),
              'compiled_alignment_smoke_test': 'passed', 'converted_checkpoint_reload': 'passed',
              'generator_parameters_unchanged_after_conversion': True, 'dataset_rows': data['rows'],
              'scope': 'technical smoke only; linguistic review pending', 'training_performed': False,
              'original_audio_modified': False}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['trainer-source', 'build-dir', 'generator', 'discriminator-info', 'pilot', 'output', 'audio-root']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_runtime(args.trainer_source, args.build_dir, args.generator,
        args.discriminator_info, args.pilot, args.output, args.audio_root), indent=2))
