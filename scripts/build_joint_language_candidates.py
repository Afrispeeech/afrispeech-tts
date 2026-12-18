"""Check exact decoded audio across languages and create reversible joint candidates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

from prepare_manifest import text_key
from index_multilingual_metadata import overlaps


def conflict_reason(languages, splits):
    if splits > 1:
        return 'joint_cross_split_exact_audio'
    if languages > 1:
        return 'cross_language_exact_audio_label_conflict'
    return None


def build(tts_root, stage):
    tts_root, stage = Path(tts_root), Path(stage)
    sources = {
        'yoruba': (tts_root / 'yoruba-candidates/2026-11-24-user-review-v1',
                   tts_root / 'yoruba-audio-audit/2026-11-23-v1/full/merged'),
        'igbo': (stage / 'candidates/igbo', stage / 'merged/igbo'),
        'hausa': (stage / 'candidates/hausa', stage / 'merged/hausa')}
    out = stage / 'joint-candidates'
    out.mkdir(exist_ok=False)
    db = sqlite3.connect(out / 'joint-audio.sqlite')
    db.execute('PRAGMA cache_size=-131072')
    db.execute('CREATE TABLE audited(language TEXT,id TEXT,split TEXT,path TEXT,digest TEXT,PRIMARY KEY(language,id))')
    policy, decoder = None, None
    provenance, software, bridge = {}, {}, {}
    try:
        for language, (candidate, merged) in sources.items():
            if not (candidate / '_SUCCESS').exists() or not (merged / '_SUCCESS').exists():
                raise ValueError('Upstream preparation incomplete')
            summary = json.loads((merged / 'summary.json').read_text())
            current_decoder = {key: summary['software'][key] for key in ['soundfile', 'libsndfile']}
            if policy is None:
                policy, decoder = summary['digest_policy'], current_decoder
            if summary['digest_policy'] != policy or current_decoder != decoder:
                raise ValueError('Decoded digest policies or decoder versions differ across languages')
            software[language] = summary['software']
            db.execute('ATTACH DATABASE ? AS source', (str(merged / 'coverage.sqlite'),))
            db.execute('INSERT INTO audited SELECT ?,id,split,path,digest FROM source.actual WHERE digest IS NOT NULL', (language,))
            db.commit()
            db.execute('DETACH DATABASE source')
            # Digest serialization is canonical little-endian float32; NumPy
            # is not used to transform samples. Verify integration against the
            # stored hashes before accepting an older audit implementation.
            import soundfile as sf
            from audit_audio import measure
            sample = db.execute('SELECT id,split,path,digest FROM audited WHERE language=? ORDER BY id LIMIT 12', (language,)).fetchall()
            for ident, split, path, digest in sample:
                row = {'utterance_id': ident, 'split': split, 'speaker_id': 'digest-bridge-check',
                       'audio_path': path, 'duration_sec': sf.info(path).duration}
                measured = measure(row, tts_root.parents[1] / 'tonal-audio-datasets/extracted' / language / 'audio')
                if measured.get('decoded_float32_sha256') != digest:
                    raise ValueError('Audit digest bridge failed; require a compatible full re-audit')
            bridge[language] = {'sample_files': len(sample), 'matching_canonical_hashes': len(sample)}
            provenance[language] = {'candidate_report_sha256': hashlib.sha256((candidate / 'report.json').read_bytes()).hexdigest(),
                                    'audit_summary_sha256': hashlib.sha256((merged / 'summary.json').read_bytes()).hexdigest()}
        db.execute('CREATE INDEX audit_digest ON audited(digest)')
        db.execute('CREATE TABLE conflicts AS SELECT digest,COUNT(DISTINCT language) languages,COUNT(DISTINCT split) splits,COUNT(*) members FROM audited GROUP BY digest HAVING COUNT(DISTINCT language)>1 OR COUNT(DISTINCT split)>1')
        db.execute('CREATE UNIQUE INDEX conflict_digest ON conflicts(digest)')
        raw = {'cross_language_groups': db.execute('SELECT COUNT(*) FROM conflicts WHERE languages>1').fetchone()[0],
               'cross_split_groups': db.execute('SELECT COUNT(*) FROM conflicts WHERE splits>1').fetchone()[0]}
        with (out / 'raw-conflict-groups.jsonl').open('w') as f:
            for digest, languages, splits, members in db.execute('SELECT * FROM conflicts'):
                f.write(json.dumps({'digest': digest, 'languages': languages, 'splits': splits, 'members': members}) + '\n')
        db.execute('CREATE TABLE kept(language TEXT,id TEXT,split TEXT,speaker TEXT,prompt TEXT,digest TEXT,PRIMARY KEY(language,id))')
        reports = {}
        for language, (candidate, _) in sources.items():
            source_report = json.loads((candidate / 'report.json').read_text())
            destination = out / language
            (destination / 'manifests').mkdir(parents=True)
            reasons, splits = Counter(), {}
            with (destination / 'excluded.jsonl').open('w') as exclusions:
                for split in ['train', 'validation', 'test']:
                    source_hash, kept_hash = hashlib.sha256(), hashlib.sha256()
                    total = count = 0
                    hours = 0.0
                    speakers = set()
                    with (candidate / 'manifests' / (split + '.jsonl')).open('rb') as inp, (destination / 'manifests' / (split + '.jsonl')).open('wb') as target:
                        for line in inp:
                            source_hash.update(line)
                            total += 1
                            row = json.loads(line)
                            audit = db.execute('SELECT a.split,a.path,a.digest,c.languages,c.splits FROM audited a LEFT JOIN conflicts c ON c.digest=a.digest WHERE a.language=? AND a.id=?', (language, row['utterance_id'])).fetchone()
                            if audit is None or audit[0] != split or audit[1] != row['audio_path']:
                                raise ValueError('Candidate lacks matching decoded audit provenance')
                            reason = conflict_reason(audit[3] or 1, audit[4] or 1)
                            if reason:
                                reasons[reason] += 1
                                exclusions.write(json.dumps({'utterance_id': row['utterance_id'], 'split': split, 'reason': reason, 'digest': audit[2]}) + '\n')
                                continue
                            target.write(line)
                            kept_hash.update(line)
                            count += 1
                            hours += row['duration_sec'] / 3600
                            speakers.add(row['speaker_id'])
                            prompt = hashlib.sha256(text_key(row['text']).encode()).hexdigest()
                            db.execute('INSERT INTO kept VALUES (?,?,?,?,?,?)', (language, row['utterance_id'], split, row['speaker_id'], prompt, audit[2]))
                    if source_hash.hexdigest() != source_report['splits'][split]['sha256']:
                        raise ValueError('Candidate manifest changed')
                    splits[split] = {'source_rows': total, 'kept': count, 'declared_hours': hours,
                                     'speakers': len(speakers), 'sha256': kept_hash.hexdigest()}
                    db.commit()
            report = {'source_candidate': str(candidate), 'splits': splits, 'exclusion_reasons': dict(reasons),
                      'excluded_rows': sum(reasons.values()), 'original_audio_modified': False,
                      'linguistic_review': 'pending', 'ready_for_joint_training': False}
            (destination / 'report.json').write_text(json.dumps(report, indent=2))
            (destination / 'manifests/_SUCCESS').touch()
            (destination / '_SUCCESS').touch()
            reports[language] = report
            print(json.dumps({'language': language, 'kept': sum(x['kept'] for x in splits.values()), 'joint_exclusions': dict(reasons)}), flush=True)
        db.execute('CREATE VIEW rows AS SELECT language,split,speaker,prompt FROM kept')
        metadata = overlaps(db)
        audio_cross = db.execute('SELECT COUNT(*) FROM (SELECT digest FROM kept GROUP BY digest HAVING COUNT(DISTINCT language)>1 OR COUNT(DISTINCT split)>1)').fetchone()[0]
        if audio_cross or metadata['speaker_cross_split_groups'] or metadata['prompt_cross_split_groups']:
            raise ValueError('Joint candidates retain cross-split/cross-language audio conflicts or metadata leakage')
        report = {'target': 'one shared Yoruba-Igbo-Hausa model', 'source_provenance': provenance,
                  'raw_decoded_audio_checks': raw, 'surviving_decoded_audio_conflict_groups': audio_cross,
                  'audit_software_by_language': software, 'canonical_digest_bridge_checks': bridge,
                  'surviving_metadata_checks': metadata, 'languages': reports, 'original_audio_modified': False,
                  'policy': 'Source recordings never deleted. Quarantine exact-audio cross-split/cross-language ambiguity in derived manifests. Preserve distinct recordings of the same words and legitimate shared speakers within a split.',
                  'limitation': 'Exact decoded hashes only; no perceptual duplicate detection or native tone validation.',
                  'ready_for_alignment_calibration': True, 'ready_for_joint_training': False}
        (out / 'report.json').write_text(json.dumps(report, indent=2))
        (out / '_SUCCESS').touch()
        print(json.dumps({'raw_audio_checks': raw, 'surviving_audio_conflicts': audio_cross, 'metadata': metadata}), flush=True)
    finally:
        db.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tts-root', type=Path, required=True)
    p.add_argument('--stage', type=Path, required=True)
    a = p.parse_args()
    build(a.tts_root, a.stage)
