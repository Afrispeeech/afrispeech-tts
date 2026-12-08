from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from validate_pocket_punctuation import build_conditions
from pocket_inference_text import WORD


class BroaderPunctuationTests(unittest.TestCase):
    def test_period_stress_and_repair_restore_exact_source(self):
        text='ow\u00f3 \u1ecd\u0300. \u1eb9\u0301 \u00f2w\u00f2'
        conditions,checks=build_conditions(text)
        self.assertTrue(checks['untouched_is_repair_noop'])
        self.assertTrue(checks['repair_identical_to_source'])
        self.assertEqual(conditions[2]['text'],text)
        for c in conditions:self.assertEqual(WORD.findall(c['text']),WORD.findall(text))

    def test_comma_control_is_labelled_different_from_period_repair(self):
        conditions,checks=build_conditions('first, second')
        self.assertEqual(checks['boundary_kind'],'comma')
        self.assertFalse(checks['repair_identical_to_source'])
        self.assertEqual(conditions[0]['text'],'first, second')
        self.assertEqual(conditions[2]['text'],'first. second')

    def test_natural_boundary_has_exclamation_preserving_control(self):
        conditions,checks=build_conditions('first!. second',True)
        self.assertEqual(conditions[-1]['text'],'first! second')
        self.assertFalse(checks['untouched_is_repair_noop'])

    def test_malformed_controls_and_missing_boundaries_rejected(self):
        for text in ['first!. second','no boundary here']:
            with self.subTest(text=text),self.assertRaises(ValueError):build_conditions(text)


if __name__=='__main__':unittest.main()
