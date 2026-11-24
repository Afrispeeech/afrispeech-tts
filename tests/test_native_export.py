import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_native_review import export


class NativeExportTests(unittest.TestCase):
    def test_copy_preserves_audio_unicode_and_unset_judgments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sample').mkdir()
            (root / 'audio').mkdir()
            audio = root / 'audio/one.flac'
            audio.write_bytes(b'original-test-audio')
            text = 'owó </script><b>ọ̀</b>'
            row = dict(utterance_id='a', speaker_id='one', split='test', text=text, raw_text=text, language='yoruba', audio_path=str(audio), recording_usable=None, transcript_correct=None, tone_correct=None, review_status='not_reviewed')
            (root / 'sample/items.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
            result = export(root / 'sample', root / 'pack', root / 'audio')
            self.assertEqual(result['items'], 1)
            item = json.loads((root / 'pack/items.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(item['text'], text)
            self.assertIsNone(item['tone_correct'])
            self.assertEqual(item['source_audio_sha256'], hashlib.sha256(audio.read_bytes()).hexdigest())
            self.assertEqual((root / 'pack' / item['review_audio']).read_bytes(), audio.read_bytes())
            page = (root / 'pack/listen.html').read_text(encoding='utf-8')
            self.assertNotIn(text, page)
            self.assertIn('owó &lt;/script&gt;', page)
            self.assertIn('\\u003c/script>', page)
            self.assertEqual(page.count('</script>'), 1)
            with zipfile.ZipFile(root / 'pack.zip') as archive:
                self.assertEqual(archive.read(item['review_audio']), audio.read_bytes())
            with self.assertRaises(FileExistsError):
                export(root / 'sample', root / 'pack', root / 'audio')

    def test_outside_audio_root_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'audio').mkdir()
            (root / 'sample').mkdir()
            outside = root / 'outside.flac'
            outside.write_bytes(b'private')
            (root / 'sample/items.jsonl').write_text(json.dumps({'utterance_id': 'a', 'audio_path': str(outside)}) + '\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                export(root / 'sample', root / 'pack', root / 'audio')
            self.assertFalse((root / 'pack').exists())


if __name__ == '__main__':
    unittest.main()
