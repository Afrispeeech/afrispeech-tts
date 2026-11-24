import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
audit = importlib.import_module("audit_audio")
merge = importlib.import_module("merge_audio_audit")
review = importlib.import_module("build_native_review")
duplicate_labels = importlib.import_module("analyze_duplicate_labels")


def row(path, ident="example", split="train"):
    return {"utterance_id": ident, "split": split, "speaker_id": ident,
            "audio_path": str(path), "duration_sec": 1.0,
            "text": "owó", "raw_text": "owo\u0301", "language": "yor"}


class AudioAuditTests(unittest.TestCase):
    def test_decode_measurements_duplicates_and_silence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wave = 0.2 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
            sf.write(root / "a.wav", wave, 16000, subtype="PCM_16")
            exact_pcm, _ = sf.read(root / "a.wav", dtype="int16")
            sf.write(root / "b.flac", exact_pcm, 16000, subtype="PCM_16")
            a = audit.measure(row(root / "a.wav"), root)
            b = audit.measure(row(root / "b.flac"), root)
            self.assertEqual(a["status"], "decoded")
            self.assertEqual(a["decoded_frames"], 16000)
            self.assertEqual(a["decoded_float32_sha256"], b["decoded_float32_sha256"])
            self.assertAlmostEqual(a["rms_dbfs"], -16.99, places=1)
            sf.write(root / "zero.flac", np.zeros(16000), 16000)
            silence = audit.measure(row(root / "zero.flac"), root)
            self.assertIn("digital_silence", silence["flags"])
            self.assertIsNone(silence["rms_dbfs"])
            self.assertEqual(silence["leading_low_level_sec"], 1)

    def test_corruption_missing_paths_and_duration_disagreement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.flac").write_bytes(b"not an audio file")
            self.assertEqual(audit.measure(row(root / "bad.flac"), root)["status"], "error")
            self.assertEqual(audit.measure(row(root / "missing.flac"), root)["status"], "error")
            sf.write(root / "short.wav", np.ones(8000) * 0.2, 16000)
            result = audit.measure(row(root / "short.wav"), root)
            self.assertIn("metadata_duration_mismatch", result["flags"])
            self.assertEqual(audit.measure(row(root / "short.wav"), root / "missing")["status"], "error")
            wave = 0.2 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
            sf.write(root / "complete.flac", wave, 16000)
            encoded = (root / "complete.flac").read_bytes()
            (root / "truncated.flac").write_bytes(encoded[:len(encoded) // 2])
            self.assertEqual(audit.measure(row(root / "truncated.flac"), root)["status"], "error")

    def test_full_shard_coverage_merge_and_unreviewed_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sf.write(root / "a.flac", np.ones(16000) * 0.2, 16000)
            (root / "bad.flac").write_bytes(b"bad")
            manifests = root / "manifests"
            manifests.mkdir()
            (manifests / "_SUCCESS").touch()
            for split in ["train", "validation", "test"]:
                rows = [row(root / "a.flac", split + "1", split), row(root / "bad.flac", split + "2", split)]
                (manifests / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
            for index in range(2):
                subprocess.run([sys.executable, str(SCRIPTS / "audit_audio.py"),
                    "--manifest-dir", str(manifests), "--output", str(root / "shards" / ("shard-" + str(index))),
                    "--allowed-audio-root", str(root), "--num-shards", "2", "--shard-index", str(index),
                    "--workers", "2"], check=True, capture_output=True, text=True)
            summary = merge.merge(manifests, root / "shards", root / "merged")
            self.assertEqual(summary["files"], 6)
            self.assertEqual(summary["status_counts"], {"decoded": 3, "error": 3})
            self.assertEqual(summary["cross_split_duplicate_groups"], 1)
            self.assertEqual(summary["coverage"]["missing"], 0)
            compared = duplicate_labels.analyze(manifests, root / "merged", root / "shards", root / "labels")
            self.assertEqual(compared["rows_in_groups"], 3)
            self.assertEqual(compared["groups_by_classification"], {"different_speaker_ids_same_transcript": 1})
            self.assertEqual(compared["cross_split_groups"], 1)
            self.assertEqual(compared["training_rows_removed"], 0)
            test_path = manifests / "test.jsonl"
            original = test_path.read_bytes()
            changed = [json.loads(line) for line in original.splitlines()]
            changed[0]["text"] = "different wording"
            test_path.write_text("".join(json.dumps(item) + "\n" for item in changed))
            with self.assertRaisesRegex(ValueError, "Source manifests differ"):
                duplicate_labels.analyze(manifests, root / "merged", root / "shards", root / "changed")
            test_path.write_bytes(original)
            pack = review.build(manifests, root / "review", per_split=1)
            self.assertEqual(pack["items"], 3)
            for line in (root / "review/items.jsonl").read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                self.assertEqual(item["review_status"], "not_reviewed")
                self.assertIsNone(item["tone_correct"])
            (root / "shards/shard-1/_SUCCESS").unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete shard"):
                merge.merge(manifests, root / "shards", root / "incomplete")


if __name__ == "__main__":
    unittest.main()
