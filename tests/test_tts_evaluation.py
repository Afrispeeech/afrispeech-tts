import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_tts import aggregate_text, edit_counts, energy_metrics, evaluate, normalize, pitch_metrics, score_text


class EvaluationTests(unittest.TestCase):
    def test_text_scoring_preserves_tones_and_underdots(self):
        self.assertEqual(normalize('  OWÓ,  ọ̀! '), 'owó ọ̀')
        self.assertEqual(score_text('owó', 'owo\u0301')['cer']['errors'], 0)
        self.assertGreater(score_text('owó', 'owò')['cer']['errors'], 0)
        self.assertEqual(score_text('owó', 'owò', True)['cer']['errors'], 0)
        self.assertGreater(score_text('ọ', 'o', True)['cer']['errors'], 0)
        self.assertIsNone(edit_counts([], ['a'])['rate'])
        self.assertEqual(edit_counts(['a'], ['x', 'y', 'z'])['rate'], 3)
        score = score_text('the cat sat', 'the big cat')
        self.assertEqual(score['wer']['errors'], 2)
        result = aggregate_text([score_text('a b c', 'a b c'), score_text('d', 'x')])
        self.assertEqual(result['wer']['rate'], 0.25)

    def test_energy_intervals_and_quiet_nonzero_audio(self):
        rate = 1000
        audio = np.r_[np.zeros(200), np.ones(400) * .1, np.zeros(300), np.ones(400) * .1, np.zeros(100)]
        result = energy_metrics(audio, rate)
        self.assertAlmostEqual(result['leading_low_energy_sec'], .2)
        self.assertAlmostEqual(result['trailing_low_energy_sec'], .1)
        self.assertEqual(result['internal_low_energy_intervals_ge_0_2s'], 1)
        self.assertAlmostEqual(result['low_energy_fraction'], 600 / 1400)
        quiet = energy_metrics(np.ones(1000) * .001, rate)
        self.assertFalse(quiet['all_zero'])
        self.assertEqual(quiet['low_energy_fraction'], 1)
        self.assertTrue(energy_metrics(np.zeros(1000), rate)['all_zero'])
        with self.assertRaises(ValueError): energy_metrics(np.array([np.nan]), rate)

    def test_pitch_recovers_known_tone_and_handles_unvoiced_audio(self):
        rate = 16000
        sine = .2 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate)
        result, track, voiced = pitch_metrics(sine, rate)
        self.assertAlmostEqual(result['median_f0_hz'], 220, delta=5)
        self.assertGreater(result['voiced_frame_fraction'], .8)
        self.assertLess(result['f0_p10_p90_range_semitones'], .5)
        silent, _, _ = pitch_metrics(np.zeros(rate), rate)
        self.assertEqual(silent['voiced_frames'], 0)
        self.assertIsNone(silent['median_f0_hz'])

    def test_prompt_provenance_mismatch_fails_before_writing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'baseline').mkdir()
            (root / 'audio').mkdir()
            (root / 'baseline/_SUCCESS').touch()
            (root / 'baseline/report.json').write_text(json.dumps({'items_sha256': 'wrong'}), encoding='utf-8')
            (root / 'items.jsonl').write_text('{}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                evaluate(root / 'baseline', root / 'items.jsonl', root / 'output', root / 'audio')
            self.assertFalse((root / 'output').exists())


if __name__ == '__main__':
    unittest.main()
