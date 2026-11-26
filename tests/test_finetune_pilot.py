import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_finetune_pilot import build, prompt_key, role
from evaluate_tts import sha


class PilotTests(unittest.TestCase):
    def source(self, root):
        source = root / 'source'
        (source / 'manifests').mkdir(parents=True)
        rows = []
        for number in range(100):
            text = 'owó ọ̀ ' + str(number)
            rows.append(dict(utterance_id=str(number), speaker_id='one', text=text, raw_text=text,
                             duration_sec=2, split='train', language='yoruba', audio_path='/original/' + str(number), quality_review_flags=[]))
        rows.append(dict(rows[0], utterance_id='duplicate-prompt'))
        rows.append(dict(rows[1], utterance_id='flagged', quality_review_flags=['rms_below_minus35_dbfs']))
        report = {'splits': {}}
        for split in ('train', 'validation', 'test'):
            path = source / 'manifests' / (split + '.jsonl')
            path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows) if split == 'train' else '', encoding='utf-8')
            report['splits'][split] = {'sha256': sha(path), 'kept': len(rows) if split == 'train' else 0}
        (source / 'report.json').write_text(json.dumps(report), encoding='utf-8')
        (source / '_SUCCESS').touch()
        return source

    def test_selection_is_reversible_prompt_separated_and_unapproved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.source(root)
            before = sha(source / 'manifests/train.jsonl')
            result = build(source, root / 'pilot', 10, 4)
            self.assertFalse(result['training_allowed'])
            self.assertEqual(result['speaker_id'], 'one')
            roles = {}
            for name in ('adaptation_train', 'adaptation_dev'):
                rows = [json.loads(x) for x in (root / 'pilot/manifests' / (name + '.jsonl')).read_text(encoding='utf-8').splitlines()]
                self.assertTrue(rows)
                self.assertTrue(all(r['split'] == 'train' and not r['quality_review_flags'] for r in rows))
                self.assertTrue(all(r['raw_text'].startswith('owó ọ̀') for r in rows))
                roles[name] = {prompt_key(r['text']) for r in rows}
                self.assertEqual(len(roles[name]), len(rows))
            self.assertFalse(roles['adaptation_train'] & roles['adaptation_dev'])
            self.assertEqual(sha(source / 'manifests/train.jsonl'), before)
            build(source, root / 'repeat', 10, 4)
            for name in roles:
                self.assertEqual((root / 'pilot/manifests' / (name + '.jsonl')).read_bytes(), (root / 'repeat/manifests' / (name + '.jsonl')).read_bytes())

    def test_changed_manifest_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.source(root)
            with (source / 'manifests/train.jsonl').open('a') as stream:stream.write('{}\n')
            with self.assertRaises(ValueError):build(source, root / 'pilot', 10, 4)
            self.assertFalse((root / 'pilot').exists())


if __name__ == '__main__':
    unittest.main()
