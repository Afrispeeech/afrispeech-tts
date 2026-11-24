#!/usr/bin/env python3
"""Apply explicit listening decisions to a new manifest version; never edit audio."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def apply(source, decisions_path, output, allowed_audio_root):
    source, decisions_path, output = map(Path, (source, decisions_path, output))
    allowed_audio_root = Path(allowed_audio_root).resolve(strict=True)
    if not (source / '_SUCCESS').is_file():
        raise ValueError('Source candidate stage is incomplete')
    report = json.loads((source / 'report.json').read_text(encoding='utf-8'))
    decisions = {}
    for line in decisions_path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        ident = row['utterance_id']
        if ident in decisions or type(row['keep_decision']) is not bool:
            raise ValueError('Duplicate ID or non-boolean decision')
        if row['review_status'] != 'user_audio_reviewed':
            raise ValueError('Decision has not been reviewed')
        path = Path(row['audio_path']).resolve(strict=True)
        path.relative_to(allowed_audio_root)
        if sha(path) != row['source_audio_sha256']:
            raise ValueError('Reviewed audio differs from source audio')
        decisions[ident] = row
    if not decisions:
        raise ValueError('No decisions supplied')
    hashes = {}
    for split in ('train', 'validation', 'test'):
        path = source / 'manifests' / (split + '.jsonl')
        hashes[split] = sha(path)
        if hashes[split] != report['splits'][split]['sha256']:
            raise ValueError('Source manifest hash mismatch')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'manifests').mkdir()
    seen = set()
    counts = Counter()
    splits = {}
    with (output / 'excluded.jsonl').open('w', encoding='utf-8') as excluded:
        for split in ('train', 'validation', 'test'):
            total = kept = 0
            hours = 0.0
            with (source / 'manifests' / (split + '.jsonl')).open(encoding='utf-8') as stream, (output / 'manifests' / (split + '.jsonl')).open('w', encoding='utf-8') as target:
                for line in stream:
                    row = json.loads(line)
                    total += 1
                    decision = decisions.get(row['utterance_id'])
                    if decision:
                        ident = row['utterance_id']
                        if ident in seen or any(row.get(k) != decision.get(k) for k in ('audio_path', 'text', 'raw_text', 'split')):
                            raise ValueError('Reviewed row identity or transcript mismatch')
                        seen.add(ident)
                        counts['accepted' if decision['keep_decision'] else 'rejected'] += 1
                        if not decision['keep_decision']:
                            excluded.write(json.dumps(decision, ensure_ascii=False) + '\n')
                            continue
                        row['audio_quality_review'] = {'status': 'accepted_by_user', 'reviewed_on': decision['reviewed_on'], 'scope': 'audio_quality_only'}
                        row['candidate_status'] = 'pending_linguistic_review'
                        line = json.dumps(row, ensure_ascii=False) + '\n'
                    target.write(line)
                    kept += 1
                    hours += row['duration_sec'] / 3600
            if total != report['splits'][split]['kept']:
                raise ValueError('Source row accounting mismatch')
            splits[split] = {'source_rows': total, 'kept': kept, 'excluded': total - kept, 'declared_hours': hours, 'sha256': sha(output / 'manifests' / (split + '.jsonl'))}
    if seen != set(decisions):
        raise ValueError('Reviewed IDs missing from source manifests')
    if any(sha(source / 'manifests' / (s + '.jsonl')) != hashes[s] for s in hashes):
        raise ValueError('Source changed during application')
    result = {'source_candidate': str(source), 'source_manifest_sha256': hashes,
              'decisions_sha256': sha(decisions_path), 'reviewed_rows': len(seen),
              'decisions': dict(counts), 'splits': splits,
              'kept_rows': sum(s['kept'] for s in splits.values()),
              'quality_review_pending_rows': sum(s['kept'] for s in splits.values()) - counts['accepted'],
              'linguistic_review': 'pending for all retained rows',
              'original_audio_modified': False, 'original_manifests_modified': False,
              'policy': 'Only explicit reviewed IDs affected; no automatic threshold exclusions.'}
    (output / 'review-decisions.jsonl').write_bytes(decisions_path.read_bytes())
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (output / 'manifests/_SUCCESS').touch()
    (output / '_SUCCESS').touch()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--decisions', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--allowed-audio-root', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(apply(args.source, args.decisions, args.output, args.allowed_audio_root), indent=2))
