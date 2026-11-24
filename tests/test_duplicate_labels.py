import importlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
duplicates = importlib.import_module("analyze_duplicate_labels")


def member(speaker="a", text="owó", flags=None):
    return {"speaker_id": speaker, "text": text, "raw_text": text, "audit_flags": flags or []}


class DuplicateLabelTests(unittest.TestCase):
    def test_speaker_and_transcript_conflicts_are_separate(self):
        self.assertEqual(duplicates.classify([member(), member()])["classification"], "same_speaker_same_transcript")
        self.assertEqual(duplicates.classify([member(), member("b")])["classification"], "different_speaker_ids_same_transcript")
        self.assertEqual(duplicates.classify([member(), member(text="òwò")])["classification"], "same_speaker_conflicting_transcripts")
        self.assertEqual(duplicates.classify([member(), member("b", "òwò")])["classification"], "different_speaker_ids_conflicting_transcripts")

    def test_tones_are_not_silently_collapsed(self):
        result = duplicates.classify([member(text="owó"), member(text="owo\u0301")])
        self.assertEqual(result["normalized_transcript_count"], 1)
        self.assertEqual(result["raw_transcript_count"], 2)
        result = duplicates.classify([member(text="owó"), member(text="òwò")])
        self.assertEqual(result["normalized_transcript_count"], 2)
        self.assertEqual(result["text_relation"], "acute_grave_accents_only")
        self.assertEqual(duplicates.classify([member(text="ẹ"), member(text="e")])["text_relation"], "other_text_difference")

    def test_silence_is_not_recommended_as_a_clean_copy(self):
        result = duplicates.classify([member(flags=["digital_silence"]), member(flags=["digital_silence"])])
        self.assertEqual(result["recommended_action"], "review_silence_or_low_level_audio")
        self.assertTrue(result["all_digital_silence"])


if __name__ == "__main__":
    unittest.main()
