#!/usr/bin/env python3
"""Prepare source-bound Pocket manifests and a train-only Unicode tokenizer corpus."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

from prepare_mms_training_data import sha


def prompt_key(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def prepare(source, output, train_hours=100, valid_limit=200, seed=20261206):
    source, output = Path(source), Path(output)
    if train_hours <= 0 or valid_limit < 1 or not (source / '_SUCCESS').exists():
        raise ValueError('Invalid limits or incomplete source candidate')
    report = json.loads((source / 'report.json').read_text(encoding='utf-8'))
    hashes = {split: sha(source / 'manifests' / (split + '.jsonl')) for split in ('train', 'validation', 'test')}
    if any(hashes[split] != report['splits'][split]['sha256'] for split in hashes):
        raise ValueError('Source manifest hash mismatch')
    # Keep complete utterances: later forced alignment supplies real word boundaries.
    pools, corpus, counts, split_prompts = {}, [], {}, {}
    for split in ('train', 'validation'):
        pool, prompts, total = [], set(), 0
        with (source / 'manifests' / (split + '.jsonl')).open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['split'] != split:
                    raise ValueError('Manifest split mismatch')
                total += 1
                prompts.add(prompt_key(row['text']))
                if split == 'train':
                    corpus.append(row['text'])
                if not row.get('quality_review_flags') and 2.4 <= row['duration_sec'] <= 12:
                    pool.append(row)
        if total != report['splits'][split]['kept']:
            raise ValueError('Source row accounting mismatch')
        pools[split], counts[split], split_prompts[split] = pool, total, prompts
    if split_prompts['train'] & split_prompts['validation']:
        raise ValueError('Train/validation prompt overlap')
    selected = {}
    for split in ('train', 'validation'):
        ordered = sorted(pools[split], key=lambda r: hashlib.sha256((str(seed) + ':' + r['utterance_id']).encode()).hexdigest())
        rows, seconds = [], 0.0
        for row in ordered:
            rows.append(row)
            seconds += row['duration_sec']
            if (split == 'train' and seconds >= train_hours * 3600) or (split == 'validation' and len(rows) >= valid_limit):
                break
        if not rows:
            raise ValueError('No eligible recordings for ' + split)
        selected[split] = rows
    if sum(r['duration_sec'] for r in selected['train']) < train_hours * 3600:
        raise ValueError('Insufficient eligible training audio for requested hours')
    if any(sha(source / 'manifests' / (s + '.jsonl')) != hashes[s] for s in hashes):
        raise ValueError('Source changed during export')
    output.mkdir(parents=True, exist_ok=False)
    lineage = []
    for split, rows in selected.items():
        manifest = []
        for index, row in enumerate(rows):
            manifest.append({'path': row['audio_path'], 'duration': row['duration_sec'], 'transcript': row['text']})
            lineage.append({'manifest': split, 'line_index': index, 'utterance_id': row['utterance_id'],
                            'speaker_id': row['speaker_id'], 'source_split': row['split'],
                            'audio_path': row['audio_path'], 'text': row['text'], 'raw_text': row['raw_text']})
        (output / (split + '-unaligned.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in manifest), encoding='utf-8')
    (output / 'train-tokenizer-text.txt').write_text('\n'.join(corpus) + '\n', encoding='utf-8')
    (output / 'lineage.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in lineage), encoding='utf-8')
    result = {'source_candidate': str(source), 'source_manifest_sha256': hashes, 'seed': seed,
              'selected': {s: {'rows': len(rows), 'declared_hours': sum(r['duration_sec'] for r in rows) / 3600,
                               'speakers': len({r['speaker_id'] for r in rows})} for s, rows in selected.items()},
              'tokenizer_corpus_rows': len(corpus), 'tokenizer_corpus_sha256': sha(output / 'train-tokenizer-text.txt'),
              'tokenizer_fit_splits': ['train'], 'word_alignments': 'pending; none fabricated',
              'selection': 'Deterministic priority sample of unflagged 2.4-12s recordings; no global dataset exclusions.',
              'linguistic_review': 'pending', 'rl_enabled': False,
              'original_audio_modified': False, 'original_manifests_modified': False}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').write_text('Unaligned Pocket data prepared. Training requires real word alignments.\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-hours', type=float, default=100)
    parser.add_argument('--valid-limit', type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.train_hours, args.valid_limit), indent=2))
