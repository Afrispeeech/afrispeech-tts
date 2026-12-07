import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pocket_wandb_logger import ProgressTail, scalar_event


class WandbLoggingTests(unittest.TestCase):
    def test_only_approved_scalars_leave_training_process(self):
        event = {'type': 'train', 'step': 5020, 'lr': .0002, 'grad_norm': .7,
                 'api_key': 'sensitive-example', 'config': '/private/path',
                 'metrics': {'loss': .2, 'transcript': 'private sentence', 'unknown_metric': 9}}
        self.assertEqual(scalar_event(event), {'global_step': 5020, 'train/loss': .2,
                                             'train/lr': .0002, 'train/grad_norm': .7})
        self.assertIsNone(scalar_event({'type': 'run_start', 'step': 5000, 'config': '/private/path'}))

    def test_nonfinite_metrics_rejected_and_validation_separate(self):
        with self.assertRaises(ValueError):scalar_event({'type': 'train', 'step': 1, 'metrics': {'loss': float('nan')}})
        self.assertEqual(scalar_event({'type': 'valid', 'step': 5500, 'metrics': {'loss': .1}}),
                         {'global_step': 5500, 'validation/loss': .1})

    def test_tail_waits_for_complete_unicode_record_and_does_not_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'progress.jsonl'
            tail = ProgressTail(path)
            self.assertEqual(tail.read(), [])
            payload = json.dumps({'type': 'train', 'step': 5001, 'note': '\u1ecd\u0300'}, ensure_ascii=False).encode('utf-8')
            cut = payload.index('\u1ecd'.encode('utf-8')) + 1
            path.write_bytes(payload[:cut])
            self.assertEqual(tail.read(), [])
            with path.open('ab') as stream:stream.write(payload[cut:] + b'\n')
            self.assertEqual(tail.read()[0]['step'], 5001)
            self.assertEqual(tail.read(), [])


if __name__ == '__main__':unittest.main()
