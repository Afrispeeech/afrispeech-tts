#!/usr/bin/env python3
"""Run the pinned trainer against local saved datasets without changing upstream code."""
import argparse
import importlib.util
import json
import math
import numbers
import os
from pathlib import Path
import sys


def run(trainer, config):
    trainer, config = Path(trainer).resolve(strict=True), Path(config).resolve(strict=True)
    values = json.loads(config.read_text(encoding='utf-8'))
    if values.get('push_to_hub') or values.get('overwrite_output_dir') or values.get('report_to'):
        raise ValueError('Smoke test must use fresh private outputs and no external trackers/uploads')
    if values.get('max_steps', 0) not in range(1, 21) or values.get('max_train_samples', 0) not in range(1, 17):
        raise ValueError('Technical smoke test is limited to 20 steps and 16 training clips')
    dataset = Path(values['dataset_name']).resolve(strict=True)
    data_report = json.loads((dataset.parent / 'report.json').read_text(encoding='utf-8'))
    if not (dataset.parent / '_SUCCESS').exists() or data_report.get('purpose') != 'technical_smoke_only':
        raise ValueError('Expected a complete technical-smoke dataset export')
    destination = Path(values['output_dir'])
    if destination.exists():
        raise ValueError('Training output must be a new directory')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', WANDB_DISABLED='true')
    sys.path.insert(0, str(trainer))
    spec = importlib.util.spec_from_file_location('afrispeech_pinned_vits_trainer', trainer / 'run_vits_finetuning.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    from datasets import load_from_disk

    original_log = module.Accelerator.log

    def checked_log(accelerator, values, step=None, **kwargs):
        scalars = {}
        for key, value in values.items():
            if hasattr(value, 'numel') and value.numel() == 1:
                value = value.item()
            if isinstance(value, numbers.Real):
                if not math.isfinite(value):
                    raise ValueError('Nonfinite training metric: ' + key)
                scalars[key] = float(value)
        if accelerator.is_main_process:
            destination.mkdir(parents=True, exist_ok=True)
            with (destination / 'technical-metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'step': step, 'metrics': scalars}) + '\n')
        return original_log(accelerator, values, step=step, **kwargs)

    module.Accelerator.log = checked_log

    def load_local(name, config_name=None, split=None, **kwargs):
        if Path(name).resolve(strict=True) != dataset or config_name is not None:
            raise ValueError('Only the specified local dataset is allowed')
        loaded = load_from_disk(str(dataset))
        if split not in ('train', 'adaptation_dev'):
            raise ValueError('Unexpected internal adaptation split')
        return loaded[split]

    module.load_dataset = load_local
    sys.argv = [str(trainer / 'run_vits_finetuning.py'), str(config)]
    module.main()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trainer', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    run(args.trainer, args.config)
