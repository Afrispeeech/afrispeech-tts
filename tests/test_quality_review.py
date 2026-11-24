import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from apply_quality_review import apply, sha


class ReviewTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'source'
        (source / 'manifests').mkdir(parents=True)
        audio = root / 'audio'
        audio.mkdir()
        rows = []
        for ident in ('accepted', 'rejected', 'unreviewed'):
            path = audio / (ident + '.flac')
            path.write_bytes(ident.encode())
            rows.append(dict(utterance_id=ident, audio_path=str(path), split='train', text='owó', raw_text='owó', duration_sec=1, quality_review_flags=['rms_below_minus35_dbfs'], candidate_status='pending_linguistic_and_quality_review'))
        report = {'splits': {}}
        for split in ('train', 'validation', 'test'):
            path = source / 'manifests' / (split + '.jsonl')
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows) if split == 'train' else '', encoding='utf-8')
            report['splits'][split] = {'kept': 3 if split == 'train' else 0, 'sha256': sha(path)}
        (source / 'report.json').write_text(json.dumps(report), encoding='utf-8')
        (source / '_SUCCESS').touch()
        decisions = [dict(row, keep_decision=i == 0, review_status='user_audio_reviewed', reviewed_on='2026-11-24', source_audio_sha256=sha(row['audio_path'])) for i, row in enumerate(rows[:2])]
        ledger = root / 'decisions.jsonl'
        ledger.write_text(''.join(json.dumps(row) + '\n' for row in decisions), encoding='utf-8')
        return source, audio, rows, decisions, ledger

    def test_scoped_review_preserves_sources_and_unreviewed_quiet_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, audio, rows, decisions, ledger = self.fixture(root)
            before = {p: sha(p) for p in root.rglob('*') if p.is_file()}
            result = apply(source, ledger, root / 'output', audio)
            self.assertEqual(result['kept_rows'], 2)
            self.assertEqual(result['quality_review_pending_rows'], 1)
            kept = [json.loads(line) for line in (root / 'output/manifests/train.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(kept[0]['text'], 'owó')
            self.assertEqual(kept[0]['candidate_status'], 'pending_linguistic_review')
            self.assertEqual(kept[1], rows[2])
            for path, digest in before.items():
                self.assertEqual(sha(path), digest)

    def test_invalid_provenance_never_marks_output_complete(self):
        for change in ('unknown_id', 'text', 'audio_hash', 'manifest_hash', 'duplicate', 'nonboolean'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                source, audio, rows, decisions, ledger = self.fixture(root)
                if change == 'unknown_id': decisions[0]['utterance_id'] = 'unknown'
                if change == 'text': decisions[0]['text'] = 'òwò'
                if change == 'audio_hash': decisions[0]['source_audio_sha256'] = '0' * 64
                if change == 'manifest_hash': (source / 'manifests/train.jsonl').write_text('changed')
                if change == 'duplicate': decisions.append(decisions[0])
                if change == 'nonboolean': decisions[0]['keep_decision'] = 'false'
                ledger.write_text(''.join(json.dumps(row) + '\n' for row in decisions), encoding='utf-8')
                with self.assertRaises(ValueError):
                    apply(source, ledger, root / 'output', audio)
                self.assertFalse((root / 'output/_SUCCESS').exists())


if __name__ == '__main__':
    unittest.main()
