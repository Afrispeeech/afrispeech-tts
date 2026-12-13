"""Protect word/tone preservation at the long-text evaluation boundary."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_pocket_long_text import compose, sentence_parts
from diagnose_pocket_yoruba import words


class LongTextTests(unittest.TestCase):
    def test_yoruba_tones_and_combining_marks_survive(self):
        text = 'Rárá, wọ́n mú u lọ. A\u0300 mọ́ ṣá! Ṣé bẹ́ẹ̀ ni?'
        parts = sentence_parts(text)
        self.assertEqual(len(parts), 3)
        self.assertEqual(' '.join(parts), text)
        self.assertEqual(words(' '.join(parts)), words(text))

    def test_composition_only_adds_boundaries(self):
        rows = [{'text': '  Rárá, wọ́n mú u lọ  '}, {'text': 'Ṣé bẹ́ẹ̀ ni?'}]
        text = compose(rows)
        self.assertEqual(text, 'Rárá, wọ́n mú u lọ. Ṣé bẹ́ẹ̀ ni?')
        self.assertEqual(words(text), words(' '.join(r['text'] for r in rows)))

    def test_quotes_do_not_drop_words(self):
        text = 'Ó sọ pé “Rárá!” Lẹ́yìn náà, ó lọ.'
        self.assertEqual(words(' '.join(sentence_parts(text))), words(text))


if __name__ == '__main__':
    unittest.main()
