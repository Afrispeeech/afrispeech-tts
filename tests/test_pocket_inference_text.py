from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pocket_inference_text import normalize_inference_text


class InferenceTextTests(unittest.TestCase):
    def test_default_keeps_original_bytes(self):
        text='ow\u00f3!. \u1ecd\u0300 \u1eb9\u0301'
        self.assertEqual(normalize_inference_text(text),(text,[]))

    def test_opt_in_preserves_exact_unicode_and_records_edit(self):
        text='ow\u00f3!. \u1ecd\u0300 \u1eb9\u0301'
        result,edits=normalize_inference_text(text,'reviewed_period')
        self.assertEqual(result,'ow\u00f3. \u1ecd\u0300 \u1eb9\u0301')
        self.assertEqual(edits,[{'start':3,'end':5,'original':'!.','replacement':'.'}])
        self.assertEqual(text,'ow\u00f3!. \u1ecd\u0300 \u1eb9\u0301')

    def test_terminal_and_url_like_patterns_are_not_changed(self):
        for text in ['ow\u00f3!.','ow\u00f3!.  ','example!.com','ow\u00f3! Next?']:
            with self.subTest(text=text):self.assertEqual(normalize_inference_text(text,'reviewed_period'),(text,[]))

    def test_idempotence(self):
        once,_=normalize_inference_text('first!. second','reviewed_period')
        self.assertEqual(normalize_inference_text(once,'reviewed_period'),(once,[]))

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):normalize_inference_text('text','strip_all_marks')


if __name__=='__main__':unittest.main()
