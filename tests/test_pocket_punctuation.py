from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_pocket_punctuation import make_cases
from diagnose_pocket_yoruba import words


class PunctuationTests(unittest.TestCase):
    def test_full_sentence_variants_preserve_words_and_tones(self):
        # Synthetic tone-bearing tokens; no recording transcript is stored in tests.
        text='ow\u00f3 \u00f2w\u00f2 \u1ecd\u0300 \u1eb9\u0301 \u00e0 \u0144 p\u00e9!. \u00ecy\u00e1 r\u00ed \u1eb9\u0300 k\u1ecd\u0301 \u00f2un l\u1ecd'
        cases=make_cases(text)
        self.assertEqual(cases[0]['text'],text)
        self.assertEqual(len(cases),6)
        for case in cases[:4]:self.assertEqual(words(case['text']),words(text))
        self.assertEqual(words(cases[4]['text'])+words(cases[5]['text']),words(text))
        self.assertEqual([c['word_count'] for c in cases],[13,13,13,13,7,6])

    def test_unexpected_or_empty_boundary_is_rejected(self):
        for text in ['No reviewed boundary','First!. Middle!. Last','!. Last','First!.']:
            with self.subTest(text=text),self.assertRaises(ValueError):make_cases(text)


if __name__=='__main__':unittest.main()
