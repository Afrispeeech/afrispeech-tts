#!/usr/bin/env python3
"""Export a provenance-checked pilot for an explicitly unreviewed technical smoke test."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate(pilot):
    pilot = Path(pilot)
    if not (pilot / '_SUCCESS').is_file():
        raise ValueError('Pilot selection is incomplete')
    report = json.loads((pilot / 'report.json').read_text(encoding='utf-8'))
    candidate = Path(report['source_candidate'])
    source = candidate / 'manifests/train.jsonl'
    if not (candidate / '_SUCCESS').is_file() or sha(source) != report['source_train_sha256']:
        raise ValueError('Source candidate provenance mismatch')
    roles, ids, prompts = {}, set(), {}
    for name in ('adaptation_train', 'adaptation_dev'):
        path = pilot / 'manifests' / (name + '.jsonl')
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if len(rows) != report['roles'][name]['rows'] or not rows:
            raise ValueError('Pilot role row count mismatch')
        for row in rows:
            if row['utterance_id'] in ids or row['split'] != 'train' or row['pilot_role'] != name or row['speaker_id'] != report['speaker_id']:
                raise ValueError('Duplicate ID, wrong split/role, or speaker mismatch')
            ids.add(row['utterance_id'])
        roles[name] = rows
        prompts[name] = {' '.join(row['text'].casefold().split()) for row in rows}
    if prompts['adaptation_train'] & prompts['adaptation_dev']:
        raise ValueError('Adaptation prompt overlap')
    wanted = {row['utterance_id']: row for rows in roles.values() for row in rows}
    matched = set()
    with source.open(encoding='utf-8') as stream:
        for line in stream:
            original = json.loads(line)
            ident = original['utterance_id']
            if ident in wanted:
                if ident in matched or any(original.get(k) != wanted[ident].get(k) for k in
                                           ('speaker_id', 'audio_path', 'text', 'raw_text', 'split', 'duration_sec', 'language')):
                    raise ValueError('Pilot row does not match source candidate')
                matched.add(ident)
    if matched != ids or sha(source) != report['source_train_sha256']:
        raise ValueError('Missing pilot IDs or source changed during validation')
    return report, roles


def prepare(pilot, output, allowed_audio_root, technical_smoke_only=False):
    if not technical_smoke_only:
        raise ValueError('This unreviewed export requires --technical-smoke-only')
    pilot, output = Path(pilot), Path(output)
    report, roles = validate(pilot)
    root = Path(allowed_audio_root).resolve(strict=True)
    for rows in roles.values():
        for row in rows:
            Path(row['audio_path']).resolve(strict=True).relative_to(root)
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from datasets import Audio, Dataset, DatasetDict

    output.mkdir(parents=True, exist_ok=False)
    (output / 'audio').mkdir()
    datasets, records = {}, []
    for source_role, dataset_role in [('adaptation_train', 'train'), ('adaptation_dev', 'adaptation_dev')]:
        examples = []
        for row in roles[source_role]:
            source = Path(row['audio_path'])
            source_hash = sha(source)
            audio, rate = sf.read(source, always_2d=True, dtype='float64')
            if audio.shape[1] != 1 or not audio.size or not np.isfinite(audio).all() or not np.any(audio):
                raise ValueError('Invalid source audio for pilot export')
            original_frames = len(audio)
            divisor = math.gcd(rate, 16000)
            converted = resample_poly(audio[:, 0], 16000 // divisor, rate // divisor) if rate != 16000 else audio[:, 0]
            target = output / 'audio' / (hashlib.sha256(row['utterance_id'].encode()).hexdigest()[:24] + '.wav')
            if target.exists():
                raise ValueError('Output audio-name collision')
            sf.write(target, converted, 16000, subtype='FLOAT')
            if sha(source) != source_hash:
                raise ValueError('Source audio changed during export')
            examples.append({'audio': str(target.resolve()), 'text': row['text'], 'raw_text': row['raw_text'],
                             'utterance_id': row['utterance_id'], 'source_split': 'train',
                             'source_speaker_id': row['speaker_id'], 'pilot_role': source_role})
            records.append({'utterance_id': row['utterance_id'], 'source_audio_sha256': source_hash,
                            'derived_audio_sha256': sha(target), 'source_rate': rate, 'source_frames': original_frames,
                            'derived_rate': 16000, 'derived_frames': len(converted), 'pilot_role': source_role})
        datasets[dataset_role] = Dataset.from_list(examples).cast_column('audio', Audio(sampling_rate=16000))
    DatasetDict(datasets).save_to_disk(str(output / 'dataset'))
    result = {'purpose': 'technical_smoke_only', 'linguistic_review': 'pending',
              'source_pilot_report_sha256': sha(pilot / 'report.json'),
              'source_pilot_manifest_sha256': {name: sha(pilot / 'manifests' / (name + '.jsonl')) for name in roles},
              'rows': {name: len(dataset) for name, dataset in datasets.items()},
              'processing': 'Separate 16kHz float WAV derivatives; polyphase resampling only. No trimming, loudness normalization, or text correction.',
              'original_audio_modified': False, 'original_manifests_modified': False,
              'production_training_approved': False}
    (output / 'audio-provenance.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allowed-audio-root', type=Path, required=True)
    parser.add_argument('--technical-smoke-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.pilot, args.output, args.allowed_audio_root, args.technical_smoke_only), indent=2))
