from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from align_pocket_language import verify_asset_language


class AlignmentLanguageTests(unittest.TestCase):
    def test_adapter_language_must_match(self):
        for language in ['yor', 'ibo', 'hau']:
            verify_asset_language({'target_lang': language}, language)
        with self.assertRaises(ValueError):
            verify_asset_language({'target_lang': 'yor'}, 'ibo')
        with self.assertRaises(ValueError):
            verify_asset_language({'target_lang': 'eng'}, 'eng')


if __name__ == '__main__':
    unittest.main()
