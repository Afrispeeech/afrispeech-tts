#!/usr/bin/env python3
"""Start only a bounded, provenance-checked supervised Pocket run; never enable RL implicitly."""
import argparse
import json
import os
from pathlib import Path
import sys

from prepare_mms_training_data import sha


def run(pocket, plan):
    pocket, plan = Path(pocket).resolve(strict=True), Path(plan).resolve(strict=True)
    import yaml
    report = json.loads((plan / 'plan.json').read_text(encoding='utf-8'))
    config_path = plan / 'config.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not (plan / '_SUCCESS').exists() or sha(config_path) != report['config_sha256']:
        raise ValueError('Training plan is incomplete or changed')
    if config.get('rl', {}).get('enabled') or config.get('refl', {}).get('enabled') or config.get('distill_cfg_coef', 0):
        raise ValueError('This entry point allows supervised adaptation only')
    if not config.get('start_from_pretrained') or not config.get('reset_text_embedding'):
        raise ValueError('New-language adaptation requires pretrained initialization and new text embeddings')
    if not 1 <= config['max_steps'] <= 1000:
        raise ValueError('Initial research run exceeds its 1000-step bound')
    if Path(config['run_dir']).exists():
        raise ValueError('Use a fresh training output directory')
    for split, field in [('train', 'train_jsonl'), ('validation', 'valid_jsonl')]:
        if sha(config['data'][field]) != report['manifest_sha256'][split]:
            raise ValueError('Frozen alignment manifest changed')
    token_path = config['model_overrides']['flow_lm.lookup_table.tokenizer_path']
    if sha(token_path) != report['tokenizer_json_sha256']:
        raise ValueError('Tokenizer changed after validation')
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(pocket))
    os.chdir(pocket)
    from training.train import main
    main(str(config_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pocket', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    run(args.pocket, args.plan)
