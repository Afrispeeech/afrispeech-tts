#!/usr/bin/env python3
"""Freeze real alignments and configure a bounded supervised Yoruba research run."""
import argparse
import json
from pathlib import Path

from prepare_mms_training_data import sha


def configure(root, pocket, output, mode):
    root, pocket, output = map(Path, (root, pocket, output))
    if mode not in ('calibration', 'pilot'):
        raise ValueError('Unknown supervised run mode')
    if mode == 'pilot' and not (root / 'calibration-training/_VERIFIED').is_file():
        raise ValueError('The calibration checkpoint must pass reload verification before the pilot')
    import yaml
    baseline = json.loads((root / 'baseline/report.json').read_text(encoding='utf-8'))
    token = json.loads((root / 'tokenizer/report.json').read_text(encoding='utf-8'))
    if not (root / 'baseline/_SUCCESS').exists() or not (root / 'tokenizer/_SUCCESS').exists():
        raise ValueError('Baseline and tokenizer must complete before training')
    if baseline['results'][0]['capped_at_max_seconds'] or token['unknown_tokens'] or token['vocabulary_size'] != 4000:
        raise ValueError('Invalid English control or tokenizer')
    groups = {'train': [root / 'alignment-calibration-train'], 'validation': [root / 'alignment-calibration-validation']} if mode == 'calibration' else {
        'train': [root / 'aligned-shards' / ('shard-' + str(i)) for i in range(4)], 'validation': [root / 'aligned-validation']}
    merged, provenance = {}, []
    for split, directories in groups.items():
        original = [json.loads(line) for line in (root / 'data' / (split + '-unaligned.jsonl')).read_text(encoding='utf-8').splitlines()]
        if mode == 'calibration':original = original[:128 if split == 'train' else 32]
        expected = {r['path']: r for r in original}
        seen, accepted = set(), []
        for directory in directories:
            if not (directory / '_SUCCESS').exists():
                raise ValueError('Incomplete alignment: ' + str(directory))
            report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
            if report['input_manifest_sha256'] != sha(root / 'data' / (split + '-unaligned.jsonl')):
                raise ValueError('Alignment source changed')
            rows = [json.loads(line) for line in (directory / 'aligned.jsonl').read_text(encoding='utf-8').splitlines()]
            rejects = [json.loads(line) for line in (directory / 'quarantined.jsonl').read_text().splitlines()]
            if len(rows) != report['accepted_rows'] or len(rows) + len(rejects) != report['input_rows']:
                raise ValueError('Alignment row counts do not reconcile')
            for row in rows + rejects:
                path = row['path']
                if path not in expected or path in seen:
                    raise ValueError('Unknown or duplicate aligned/quarantined path')
                seen.add(path)
            for row in rows:
                if row['transcript'] != expected[row['path']]['transcript'] or [w['word'] for w in row['words']] != row['transcript'].split():
                    raise ValueError('Aligned transcript mismatch')
            accepted.extend(rows)
            provenance.append({'directory': str(directory), 'aligned_sha256': sha(directory / 'aligned.jsonl'), 'report_sha256': sha(directory / 'report.json')})
        if seen != set(expected):
            raise ValueError('Alignment coverage is incomplete')
        merged[split] = accepted
    if {r['transcript'].casefold() for r in merged['train']} & {r['transcript'].casefold() for r in merged['validation']}:
        raise ValueError('Training and validation prompt overlap')
    if len(merged['train']) < 16 or len(merged['validation']) < 8:
        raise ValueError('Insufficient aligned rows')
    output.mkdir(parents=True, exist_ok=False)
    manifests = {}
    for split, rows in merged.items():
        path = output / (split + '.jsonl')
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        manifests[split] = str(path.resolve())
    config = yaml.safe_load((pocket / 'training/configs/finetune_language.yaml').read_text())
    config.update(model_config=str((root / 'teacher-local.yaml').resolve()),
                  model_overrides={'flow_lm.lookup_table.tokenizer_path': str((root / 'tokenizer/tokenizer.json').resolve()), 'replace_characters': {}},
                  start_from_pretrained=True, reset_text_embedding=True,
                  run_dir=str((output / 'run').resolve()), batch_size=2 if mode == 'calibration' else 8,
                  grad_accum_steps=1 if mode == 'calibration' else 8,
                  max_steps=50 if mode == 'calibration' else 1000, seed=20261206,
                  compile=False, stats_ema_steps=50 if mode == 'calibration' else 1000,
                  log_freq=1 if mode == 'calibration' else 10, valid_freq=25 if mode == 'calibration' else 100,
                  ckpt_freq=25 if mode == 'calibration' else 100, num_ckpt_keep=3,
                  num_valid_batches=2 if mode == 'calibration' else 10,
                  sample_sentences=[], sample_freq=100000, rl={'enabled': False}, refl={'enabled': False})
    config['optim'] = {'type': 'adamw', 'lr': 2e-4, 'schedule': 'constant', 'warmup_steps': 10 if mode == 'calibration' else 100, 'max_norm': 1.0}
    config['data'].update(train_jsonl=manifests['train'], valid_jsonl=manifests['validation'],
                          max_duration_sec=12.0, max_voice_prompt_sec=5.0, precompute=False,
                          loader_procs=1, num_bucket_batches=2, prompt_trim_max_sec=0.5, final_punct_dropout=0.3)
    path = output / 'config.yaml'
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    report = {'mode': mode, 'config_sha256': sha(path), 'manifest_sha256': {s: sha(p) for s, p in manifests.items()},
              'baseline_report_sha256': sha(root / 'baseline/report.json'), 'tokenizer_report_sha256': sha(root / 'tokenizer/report.json'),
              'tokenizer_json_sha256': token['json_sha256'], 'alignment_provenance': provenance,
              'data': {s: {'rows': len(rows), 'hours': sum(r['duration'] for r in rows) / 3600} for s, rows in merged.items()},
              'purpose': 'supervised experimental Yoruba adaptation', 'linguistic_approval': False, 'rl_enabled': False}
    (output / 'plan.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'pocket', 'output'):parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mode', choices=['calibration', 'pilot'], required=True)
    args = parser.parse_args()
    print(json.dumps(configure(args.root, args.pocket, args.output, args.mode), indent=2))
