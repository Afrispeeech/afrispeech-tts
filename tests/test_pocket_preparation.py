import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_pocket_data import prepare
from prepare_mms_training_data import sha
from align_pocket_yoruba import checked_audio_path
from configure_pocket_training import configure
from run_pocket_supervised import run
from resume_pocket_supervised import resume


class PocketPreparationTests(unittest.TestCase):
    def test_continuation_requires_completed_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'pilot-training').mkdir()
            (root / 'pilot-training/plan.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Diagnostics must finish'):
                resume(root, root)
            self.assertFalse((root / 'continuation-5000').exists())

    def test_continuation_rejects_rl_before_creating_outputs(self):
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / 'pilot-training'
            old.mkdir()
            config = old / 'config.yaml'
            config.write_text(yaml.safe_dump({'rl': {'enabled': True}}))
            (old / 'plan.json').write_text(json.dumps({'config_sha256': sha(config)}))
            diagnostics = root / 'diagnostics-v1'
            diagnostics.mkdir()
            (diagnostics / '_SUCCESS').touch()
            (diagnostics / 'diagnostics.json').write_text(json.dumps({
                'crop_audit': {'counts': {'decoded_crops': 60, 'finite_crops': 60,
                    'cuts_inside_aligned_word': 0, 'target_end_before_last_word': 0}},
                'test_set_used_for_tuning': False, 'results': [{}] * 60}))
            with self.assertRaisesRegex(ValueError, 'Only supervised'):
                resume(root, root)
            self.assertFalse((root / 'continuation-5000').exists())

    def test_pilot_requires_successful_calibration_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'reload verification'):
                configure(root, root, root / 'pilot', 'pilot')
            self.assertFalse((root / 'pilot').exists())

    def test_supervised_entry_point_rejects_rl_even_with_valid_config_hash(self):
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'config.yaml'
            config.write_text(yaml.safe_dump({'rl': {'enabled': True}}))
            (root / 'plan.json').write_text(json.dumps({'config_sha256': sha(config)}))
            (root / '_SUCCESS').touch()
            with self.assertRaisesRegex(ValueError, 'supervised adaptation only'):
                run(root, root)

    @unittest.skipIf(sys.platform == 'win32', 'Symlink creation can require Windows privileges')
    def test_symlink_parent_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            target = root / 'outside'
            target.mkdir()
            allowed = root / 'allowed'
            allowed.mkdir()
            link = allowed / 'link'
            link.symlink_to(target, target_is_directory=True)
            with self.assertRaises(ValueError):
                checked_audio_path(link / 'recording.flac', allowed, {})

    def test_audio_path_parent_is_cached_and_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            audio = root / 'audio'
            audio.mkdir()
            recording = audio / 'recording.flac'
            recording.touch()
            cache = {}
            self.assertEqual(checked_audio_path(recording, audio, cache), recording)
            self.assertEqual(checked_audio_path(audio / 'second.flac', audio, cache), audio / 'second.flac')
            self.assertEqual(len(cache), 1)
            with self.assertRaises(ValueError):checked_audio_path(root / 'outside.flac', audio, cache)

    def source(self, root, overlap=False):
        source = root / 'candidate'
        (source / 'manifests').mkdir(parents=True)
        report = {'splits': {}}
        for split in ['train', 'validation', 'test']:
            rows = []
            for i in range(5):
                text = ('owó ọ̀ ' if split == 'train' or overlap else 'Ìfẹ́ ') + str(i)
                rows.append(dict(utterance_id=split + str(i), split=split, speaker_id=split + 'speaker', text=text, raw_text=text,
                                 audio_path='/source/' + split + str(i) + '.flac', duration_sec=4, quality_review_flags=[]))
            if split == 'train':rows.append(dict(rows[0], utterance_id='flagged', text='flagged training text', quality_review_flags=['quiet']))
            path = source / 'manifests' / (split + '.jsonl')
            path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
            report['splits'][split] = {'kept': len(rows), 'sha256': sha(path)}
        (source / 'report.json').write_text(json.dumps(report), encoding='utf-8')
        (source / '_SUCCESS').touch()
        return source

    def test_train_only_corpus_and_no_invented_word_times(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.source(root)
            before = sha(source / 'manifests/train.jsonl')
            report = prepare(source, root / 'pocket', train_hours=8 / 3600, valid_limit=2)
            self.assertEqual(report['tokenizer_corpus_rows'], 6)
            corpus = (root / 'pocket/train-tokenizer-text.txt').read_text(encoding='utf-8')
            self.assertIn('owó ọ̀', corpus)
            self.assertNotIn('Ìfẹ́', corpus)
            rows = [json.loads(x) for x in (root / 'pocket/train-unaligned.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertTrue(all(set(r) == {'path', 'duration', 'transcript'} for r in rows))
            self.assertEqual(len(rows), 2)
            self.assertEqual(before, sha(source / 'manifests/train.jsonl'))
            self.assertFalse(report['rl_enabled'])

    def test_prompt_overlap_and_changed_provenance_rejected(self):
        for changed in ['overlap', 'hash']:
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = self.source(root, overlap=changed == 'overlap')
                if changed == 'hash':
                    with (source / 'manifests/train.jsonl').open('a') as stream:stream.write('{}\n')
                with self.assertRaises(ValueError):prepare(source, root / 'pocket', 8 / 3600, 2)
                self.assertFalse((root / 'pocket').exists())


if __name__ == '__main__':unittest.main()
