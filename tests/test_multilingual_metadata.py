from pathlib import Path
import sqlite3
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from index_multilingual_metadata import overlaps
from prepare_manifest import text_key


class MultilingualMetadataTests(unittest.TestCase):
    def test_cross_language_split_leakage_detected(self):
        db = sqlite3.connect(':memory:')
        db.execute('CREATE TABLE rows (language TEXT, split TEXT, speaker TEXT, prompt TEXT)')
        db.executemany('INSERT INTO rows VALUES (?,?,?,?)', [
            ('yor', 'train', 'shared', 'same'), ('ibo', 'test', 'shared', 'different'),
            ('hau', 'validation', 'other', 'same')])
        r = overlaps(db)
        self.assertEqual(r['speaker_cross_split_groups'], 1)
        self.assertEqual(r['prompt_cross_split_groups'], 1)
        self.assertEqual(r['speaker_cross_language_groups'], 1)
        db.close()

    def test_tone_distinctions_not_removed_from_duplicate_key(self):
        self.assertNotEqual(text_key('owó'), text_key('owò'))
        self.assertEqual(text_key('O\u0301'), text_key('ó'))


if __name__ == '__main__':
    unittest.main()
