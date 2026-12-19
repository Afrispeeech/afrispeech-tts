import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from train_separate_pocket_language import valid_timing
from train_pocket_language_tokenizer import lossless_piece_tie


class AlignmentGate(unittest.TestCase):
    def row(self, start=0.1, end=0.4, word='ọ́'):
        return {'duration': 1.0, 'transcript': 'ọ́', 'words': [{'word': word, 'start': start, 'end': end}]}

    def test_preserves_tone_spelling(self):
        valid_timing(self.row())
        with self.assertRaises(ValueError): valid_timing(self.row(word='o'))

    def test_rejects_missing_nonfinite_and_invalid_timing(self):
        for start, end in [(None, None), (math.nan, .4), (.1, math.inf), (-.1, .4), (.4, .1), (.1, 2.0)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                valid_timing(self.row(start, end))

    def test_only_same_literal_text_and_piece_multiset_ties_are_allowed(self):
        pieces = {0: 'ọ́', 1: '!', 2: '!!!', 3: 'o', 4: '!!!?', 5: 'rị', 6: 'rịrị'}.__getitem__
        self.assertTrue(lossless_piece_tie([0, 1, 2], [0, 2, 1], pieces))
        self.assertTrue(lossless_piece_tie([5, 6], [6, 5], pieces))
        self.assertFalse(lossless_piece_tie([0, 3], [3, 0], pieces))
        self.assertFalse(lossless_piece_tie([0, 1], [3, 1], pieces))
        self.assertFalse(lossless_piece_tie([0, 1, 2], [0, 1, 4], pieces))
        self.assertFalse(lossless_piece_tie([0, 1], [0, 1, 1], pieces))
        self.assertFalse(lossless_piece_tie([0, 1], [0, 1], pieces))


if __name__ == '__main__': unittest.main()
