import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_mms_training_data import prepare, validate
from run_local_mms_training import run
from build_finetune_pilot import build
import test_finetune_pilot as pilot_fixture


class TrainingSetupTests(unittest.TestCase):
    def test_unreviewed_export_requires_explicit_smoke_scope(self):
        with self.assertRaisesRegex(ValueError, 'technical-smoke-only'):
            prepare('unused', 'unused', 'unused')

    def test_source_bound_pilot_validation_and_transcript_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = pilot_fixture.PilotTests().source(root)
            build(source, root / 'pilot', 10, 4)
            report, roles = validate(root / 'pilot')
            self.assertEqual(len(roles['adaptation_train']), report['roles']['adaptation_train']['rows'])
            path = root / 'pilot/manifests/adaptation_train.jsonl'
            rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
            rows[0]['text'] = 'tampered text'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'does not match source'):
                validate(root / 'pilot')

    def test_training_wrapper_rejects_uploads_and_long_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'config.json'
            for values in [{'push_to_hub': True}, {'report_to': ['wandb']}, {'overwrite_output_dir': True},
                           {'max_steps': 21, 'max_train_samples': 16}, {'max_steps': 20, 'max_train_samples': 17}]:
                config.write_text(json.dumps(values), encoding='utf-8')
                with self.assertRaises(ValueError):run(root, config)


if __name__ == '__main__':
    unittest.main()
