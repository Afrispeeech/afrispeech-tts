"""Prepare balanced language inputs, real-alignment provenance and calibration rows."""
import argparse
import json
from pathlib import Path
from prepare_mms_training_data import sha
from prepare_pocket_data import prepare


def build(tts_root, stage):
    tts_root, stage = Path(tts_root), Path(stage)
    joint = stage / 'joint-candidates'
    if not (joint / '_SUCCESS').exists():
        raise ValueError('Joint audio/metadata checks are incomplete')
    report = json.loads((joint / 'report.json').read_text())
    if report['surviving_decoded_audio_conflict_groups']:
        raise ValueError('Unresolved joint audio conflict')
    root = stage / 'alignment-inputs'
    root.mkdir(exist_ok=False)
    pocket_root = tts_root / 'pocket-training/2026-12-06-v1'
    prior = {}
    provenance = []
    for path in list((pocket_root / 'aligned-shards').glob('shard-*/aligned.jsonl')) + [pocket_root / 'aligned-validation/aligned.jsonl']:
        if path.exists():
            provenance.append({'path': str(path), 'sha256': sha(path)})
            for line in path.read_text().splitlines():
                row = json.loads(line)
                prior[row['path']] = row
    summaries = {}
    for language in ['yoruba', 'igbo', 'hausa']:
        output = root / language
        summary = prepare(joint / language, output, train_hours=100, valid_limit=200)
        calibration, lineage, reuse_counts, pending_counts = [], [], {}, {}
        for split in ['train', 'validation']:
            rows = [json.loads(line) for line in (output / (split + '-unaligned.jsonl')).read_text().splitlines()]
            reused, pending = [], []
            for row in rows:
                old = prior.get(row['path']) if language == 'yoruba' else None
                if old is not None and old['transcript'] == row['transcript'] and abs(old['duration'] - row['duration']) < 1e-6:
                    reused.append(old)
                else:
                    pending.append(row)
            (output / (split + '-reused-aligned.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in reused))
            (output / (split + '-pending-alignment.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in pending))
            reuse_counts[split], pending_counts[split] = len(reused), len(pending)
            for row in rows[:30]:
                calibration.append(row)
                lineage.append({'path': row['path'], 'source_split': split})
        if len(calibration) != 60 or len({r['path'] for r in calibration}) != 60:
            raise ValueError('Need 30 distinct train and 30 validation calibration recordings')
        file = output / 'calibration.jsonl'
        file.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in calibration))
        (output / 'calibration-lineage.json').write_text(json.dumps(lineage, indent=2))
        summary.update(reused_alignment_rows=reuse_counts, pending_alignment_rows=pending_counts,
                       calibration_rows=60, calibration_manifest_sha256=sha(file),
                       reuse_provenance=provenance if language == 'yoruba' else [],
                       language_conditioning='Not inserted into alignment transcripts; implement as learned non-spoken conditioning after alignment/cropping',
                       calibration_quality='pending; accepted word boundaries still require linguistic review')
        (output / 'alignment-preparation.json').write_text(json.dumps(summary, indent=2))
        summaries[language] = summary
        print(json.dumps({'language': language, 'selected': summary['selected'], 'reused': reuse_counts, 'pending': pending_counts}), flush=True)
    (root / 'report.json').write_text(json.dumps({'target': 'one shared Yoruba-Igbo-Hausa TTS model',
        'languages': summaries, 'joint_candidate_report_sha256': sha(joint / 'report.json'),
        'source_audio_modified': False, 'transcripts_modified': False, 'final_test_used_for_alignment': False,
        'full_joint_training_ready': False, 'next_gate': 'language-specific alignment calibration and reviewed word-boundary/coverage checks'}, indent=2))
    (root / '_SUCCESS').touch()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tts-root', type=Path, required=True)
    p.add_argument('--stage', type=Path, required=True)
    a = p.parse_args()
    build(a.tts_root, a.stage)
