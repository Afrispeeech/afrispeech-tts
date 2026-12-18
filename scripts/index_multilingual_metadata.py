"""Index three-language metadata integrity without creating a joint training set."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3

from prepare_manifest import text_key


def overlaps(db):
    result = {}
    for field in ['speaker', 'prompt']:
        result[field + '_cross_split_groups'] = db.execute(
            'SELECT COUNT(*) FROM (SELECT ' + field + ' FROM rows GROUP BY ' + field + ' HAVING COUNT(DISTINCT split)>1)').fetchone()[0]
        result[field + '_cross_language_groups'] = db.execute(
            'SELECT COUNT(*) FROM (SELECT ' + field + ' FROM rows GROUP BY ' + field + ' HAVING COUNT(DISTINCT language)>1)').fetchone()[0]
    return result


def build(tts_root, output):
    tts_root, output = Path(tts_root), Path(output)
    sources = {
        'yor': tts_root / 'naijavoices-yoruba/2026-11-18-v2/manifests',
        'ibo': tts_root / 'naijavoices-extra/2026-11-23-v1/igbo/manifests',
        'hau': tts_root / 'naijavoices-extra/2026-11-23-v1/hausa/manifests'}
    output.mkdir(parents=True, exist_ok=False)
    db = sqlite3.connect(output / 'joint-metadata.sqlite')
    db.execute('CREATE TABLE rows (id TEXT PRIMARY KEY, language TEXT, split TEXT, speaker TEXT, prompt TEXT)')
    provenance, counts, hours = {}, Counter(), defaultdict(float)
    try:
        for language, source in sources.items():
            provenance[language] = {}
            for split in ['train', 'validation', 'test']:
                file = source / (split + '.jsonl')
                digest, total, batch = hashlib.sha256(), 0, []
                with file.open('rb') as stream:
                    for line in stream:
                        digest.update(line)
                        row = json.loads(line)
                        if row['split'] != split or row['language'] != language:
                            raise ValueError('Source manifest identity mismatch')
                        prompt = hashlib.sha256(text_key(row['text']).encode()).hexdigest()
                        batch.append((row['utterance_id'], language, split, row['speaker_id'], prompt))
                        total += 1
                        counts[language + '/' + split] += 1
                        hours[language + '/' + split] += row['duration_sec'] / 3600
                        if len(batch) >= 10000:
                            db.executemany('INSERT INTO rows VALUES (?,?,?,?,?)', batch)
                            batch.clear()
                if batch:
                    db.executemany('INSERT INTO rows VALUES (?,?,?,?,?)', batch)
                db.commit()
                provenance[language][split] = {'path': str(file), 'sha256': digest.hexdigest(), 'rows': total}
                print(json.dumps({'language': language, 'split': split, 'rows': total}), flush=True)
        db.execute('CREATE INDEX speaker_idx ON rows(speaker)')
        db.execute('CREATE INDEX prompt_idx ON rows(prompt)')
        result = overlaps(db)
        report = {'target': 'one final Yoruba-Igbo-Hausa model', 'source_manifests': provenance,
                  'rows': dict(counts), 'declared_hours': dict(hours), 'overlap_checks': result,
                  'scope': 'metadata integrity only; final-test IDs checked for leakage, not model tuning',
                  'audio_cross_language_duplicates': 'pending full decoded-audio audit and joint digest index',
                  'tokenizer_fit': 'not started; train-only joint corpus must pass integrity and language coverage checks',
                  'language_conditioning': 'planned learned non-spoken conditioning; not implemented by this index',
                  'ready_for_joint_training': False,
                  'text_policy': 'Existing NFC text and diacritics preserved. Case folding is only for duplicate keys, never training transcripts.',
                  'speaker_namespace_policy': 'Source speaker IDs treated as global within NaijaVoices; shared IDs are flagged, not rewritten.'}
        (output / 'report.json').write_text(json.dumps(report, indent=2))
        (output / '_SUCCESS').touch()
        print(json.dumps({'overlap_checks': result, 'ready_for_joint_training': False}), flush=True)
    finally:
        db.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tts-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    build(a.tts_root, a.output)
