#!/usr/bin/env python3
"""Select a reversible single-speaker review pilot, without approving training."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

from evaluate_tts import sha


def prompt_key(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def role(text, seed):
    digest = hashlib.sha256((str(seed) + ':pilot-prompt:' + prompt_key(text)).encode()).hexdigest()
    return 'adaptation_dev' if int(digest, 16) % 10 == 0 else 'adaptation_train'


def build(source, output, train_seconds=600, dev_seconds=60, seed=20261126):
    source, output = Path(source), Path(output)
    if train_seconds <= 0 or dev_seconds <= 0 or not (source / '_SUCCESS').is_file():
        raise ValueError('Invalid targets or incomplete candidate source')
    report = json.loads((source / 'report.json').read_text(encoding='utf-8'))
    for split in ('train', 'validation', 'test'):
        if sha(source / 'manifests' / (split + '.jsonl')) != report['splits'][split]['sha256']:
            raise ValueError('Candidate manifest hash mismatch')
    profiles = defaultdict(lambda: {'rows': 0, 'seconds': 0.0, 'eligible_rows': 0,
                                   'adaptation_train_seconds': 0.0, 'adaptation_dev_seconds': 0.0})
    source_train = source / 'manifests/train.jsonl'
    total = 0
    with source_train.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] != 'train':
                raise ValueError('Non-training row in source training manifest')
            total += 1
            p = profiles[row['speaker_id']]
            p['rows'] += 1
            p['seconds'] += row['duration_sec']
            if not row.get('quality_review_flags') and 1 <= row['duration_sec'] <= 12:
                p['eligible_rows'] += 1
                p[role(row['text'], seed) + '_seconds'] += row['duration_sec']
    if total != report['splits']['train']['kept']:
        raise ValueError('Candidate row accounting mismatch')
    ranking = sorted(profiles, key=lambda s: (-min(profiles[s]['adaptation_train_seconds'] / train_seconds,
                                                  profiles[s]['adaptation_dev_seconds'] / dev_seconds),
                                             -profiles[s]['adaptation_train_seconds'], s))
    if not ranking or not profiles[ranking[0]]['adaptation_dev_seconds']:
        raise ValueError('No speaker with both adaptation roles')
    speaker = ranking[0]
    pools = {'adaptation_train': [], 'adaptation_dev': []}
    with source_train.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['speaker_id'] == speaker and not row.get('quality_review_flags') and 1 <= row['duration_sec'] <= 12:
                pools[role(row['text'], seed)].append(row)
    selected = {}
    for name, target in [('adaptation_train', train_seconds), ('adaptation_dev', dev_seconds)]:
        pool = sorted(pools[name], key=lambda r: hashlib.sha256((str(seed) + ':' + r['utterance_id']).encode()).hexdigest())
        rows, seconds = [], 0.0
        prompts = set()
        for row in pool:
            key = prompt_key(row['text'])
            if key in prompts:
                continue
            prompts.add(key)
            rows.append(dict(row, pilot_role=name, pilot_review_status='pending_audio_transcript_and_tone_review'))
            seconds += row['duration_sec']
            if seconds >= target:
                break
        selected[name] = rows
    if not all(selected.values()) or {prompt_key(r['text']) for r in selected['adaptation_train']} & {prompt_key(r['text']) for r in selected['adaptation_dev']}:
        raise ValueError('Empty role or prompt overlap')
    if sha(source_train) != report['splits']['train']['sha256']:
        raise ValueError('Source changed during pilot selection')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'manifests').mkdir()
    reviews = []
    for name, rows in selected.items():
        (output / 'manifests' / (name + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        for row in rows:
            item = {k: row[k] for k in ('utterance_id', 'speaker_id', 'split', 'audio_path', 'raw_text', 'text', 'language', 'pilot_role')}
            item.update(review_status='not_reviewed', reviewer_id=None, transcript_correct=None,
                        tone_correct=None, recording_usable=None, corrected_transcript=None, notes='')
            reviews.append(item)
    (output / 'review-sample').mkdir()
    (output / 'review-sample/items.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in reviews), encoding='utf-8')
    result = {'source_candidate': str(source), 'source_train_sha256': report['splits']['train']['sha256'],
              'speaker_id': speaker, 'seed': seed, 'source_train_rows': total, 'profiled_speakers': len(profiles),
              'speaker_profile': profiles[speaker], 'requested_train_seconds': train_seconds, 'requested_dev_seconds': dev_seconds,
              'roles': {name: {'rows': len(rows), 'declared_seconds': sum(r['duration_sec'] for r in rows)} for name, rows in selected.items()},
              'review_items': len(reviews), 'training_allowed': False,
              'pending': ['Explicit audio/transcript/tone review of selected records', 'Compatible trainer and discriminator-equipped MMS training checkpoint'],
              'selection': 'One source speaker ID, priority unflagged 1-12s train recordings. No global quality exclusions. Unique normalized prompts per role.',
              'split_policy': 'All selected rows retain source split=train. Adaptation-dev is an internal subset of train, not the fixed validation/test benchmark.',
              'original_audio_modified': False, 'original_manifests_modified': False}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').write_text('Pilot candidate selected; training approval not established.\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-seconds', type=float, default=600)
    parser.add_argument('--dev-seconds', type=float, default=60)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.train_seconds, args.dev_seconds), indent=2))
