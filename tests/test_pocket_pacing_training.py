import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from train_pocket_pacing import timing, select


def sample(index, duration=.25):
    words = [{'word': 'ọ̀rọ̀', 'start': i * duration, 'end': (i + 1) * duration} for i in range(10)]
    return {'path': '/audio/' + str(index), 'duration': 10 * duration,
            'transcript': ' '.join('ọ̀rọ̀' for _ in words), 'words': words}


class PacingTrainingTests(unittest.TestCase):
    def test_rate_excludes_gaps_but_keeps_valid_words(self):
        row = sample(0)
        row['words'][-1]['start'] += .05
        item = timing(row)
        self.assertGreater(item['aligned_word_rate'], item['span_word_rate'])
        self.assertEqual(item['words'], 10)

    def test_missing_and_overlapping_timings_rejected(self):
        row = sample(0)
        row['words'][2]['end'] = None
        self.assertIsNone(timing(row))
        row = sample(0)
        row['words'][2]['start'] = 0
        self.assertIsNone(timing(row))

    def test_selection_keeps_source_objects_and_tone_marks(self):
        rows = [sample(i, .16 + (i % 100) * .003) for i in range(5000)]
        before = copy.deepcopy(rows)
        speakers = {r['path']: 'speaker' for r in rows}
        chosen, report = select(rows, speakers)
        self.assertEqual(rows, before)
        originals = {r['path']: r for r in rows}
        self.assertEqual(len(chosen), len({r['path'] for r in chosen}))
        for row in chosen:
            self.assertIs(row, originals[row['path']])
        self.assertLess(report['candidate_aligned_word_rate_median'], report['eligible_aligned_word_rate_median'])
        self.assertAlmostEqual(report['replay_rows'] / report['rows'], .30, places=3)


if __name__ == '__main__':
    unittest.main()
