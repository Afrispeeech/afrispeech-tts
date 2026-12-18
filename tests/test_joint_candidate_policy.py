import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_joint_language_candidates import conflict_reason
from analyze_duplicate_labels import classify


class JointCandidatePolicyTests(unittest.TestCase):
    def test_same_words_different_recordings_are_not_audio_conflicts(self):
        self.assertIsNone(conflict_reason(1, 1))

    def test_exact_audio_across_language_labels_is_quarantined(self):
        self.assertEqual(conflict_reason(2, 1), 'cross_language_exact_audio_label_conflict')
        self.assertEqual(conflict_reason(2, 2), 'joint_cross_split_exact_audio')

    def test_tone_conflicts_remain_conflicts(self):
        result = classify([{'speaker_id': 's', 'text': 'owó', 'raw_text': 'owó', 'audit_flags': []},
                           {'speaker_id': 's', 'text': 'owò', 'raw_text': 'owò', 'audit_flags': []}])
        self.assertEqual(result['classification'], 'same_speaker_conflicting_transcripts')
        self.assertEqual(result['text_relation'], 'acute_grave_accents_only')


if __name__ == '__main__':
    unittest.main()
