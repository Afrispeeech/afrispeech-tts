import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from experiment_pocket_pauses import insert_gaps


class PausePreservationTests(unittest.TestCase):
    def test_only_silence_added_and_speech_recoverable(self):
        a = np.zeros(200, dtype=np.int16)
        a[10:60] = np.arange(50, dtype=np.int16) * 100
        b = np.zeros(200, dtype=np.int16)
        b[70:130] = -1300
        source = np.concatenate([a, b])
        out, audit = insert_gaps(source, [200, 200], 1000, 120)
        self.assertEqual(len(out), 520)
        np.testing.assert_array_equal(out[:200], a)
        np.testing.assert_array_equal(out[320:], b)
        self.assertFalse(np.any(out[200:320]))
        self.assertTrue(audit['all_original_samples_preserved'])

    def test_loud_or_abrupt_boundary_is_untouched(self):
        source = np.full(400, 2000, dtype=np.int16)
        out, audit = insert_gaps(source, [200, 200], 1000, 240)
        np.testing.assert_array_equal(out, source)
        self.assertFalse(audit['boundary_checks'][0]['quiet_boundary'])
        self.assertEqual(audit['inserted_gaps'], [])

    def test_mismatched_lengths_rejected(self):
        with self.assertRaises(ValueError):
            insert_gaps(np.zeros(20, dtype=np.int16), [10, 9], 24000, 120)


if __name__ == '__main__':
    unittest.main()
