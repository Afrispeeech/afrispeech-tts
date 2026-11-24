import hashlib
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
candidate = importlib.import_module("build_candidate_dataset")
merger = importlib.import_module("merge_audio_audit")
labels = importlib.import_module("analyze_duplicate_labels")


class CandidateTests(unittest.TestCase):
    def test_reversible_selection_keeps_flagged_speech_and_drops_only_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio"
            audio.mkdir()
            # Quiet but nonzero speech-like signal must not be rejected by RMS.
            sf.write(audio / "quiet.flac", np.sin(np.arange(16000) * 0.1) * 0.003, 16000)
            sf.write(audio / "other.flac", np.sin(np.arange(16000) * 0.2) * 0.2, 16000)
            sf.write(audio / "zero.flac", np.zeros(16000), 16000)
            (audio / "bad.flac").write_bytes(b"bad file")
            originals = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in audio.iterdir()}
            def row(ident, file, speaker, split, text="owó"):
                return {"utterance_id": ident, "audio_path": str(audio / file), "speaker_id": speaker,
                        "split": split, "text": text, "raw_text": text, "language": "yor", "duration_sec": 1.0}
            rows = {"train": [row("a", "quiet.flac", "one", "train"), row("b", "quiet.flac", "one", "train"),
                              row("c", "quiet.flac", "one", "train"), row("broken", "bad.flac", "four", "train")],
                    "validation": [row("d", "other.flac", "two", "validation")],
                    "test": [row("e", "zero.flac", "three", "test"), row("f", "zero.flac", "five", "test", "òwò")]}
            manifests = root / "source"
            manifests.mkdir()
            (manifests / "_SUCCESS").touch()
            for split, items in rows.items():
                (manifests / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
            source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in manifests.iterdir()}
            subprocess.run([sys.executable, str(SCRIPTS / "audit_audio.py"), "--manifest-dir", str(manifests),
                            "--allowed-audio-root", str(audio), "--output", str(root / "shards/shard-0"),
                            "--workers", "1"], check=True, capture_output=True, text=True)
            merger.merge(manifests, root / "shards", root / "shards/merged")
            labels.analyze(manifests, root / "shards/merged", root / "shards", root / "labels")
            report = candidate.build(manifests, root / "shards", root / "labels", root / "candidate", audio, sample_size=2)
            self.assertEqual(report["source_rows"], 7)
            self.assertEqual(report["exclusion_reasons"], {"label_consistent_exact_duplicate": 2,
                             "confirmed_read_decode_failure": 1, "digital_silence": 2})
            self.assertEqual(report["splits"]["train"]["kept"], 1)
            kept = json.loads((root / "candidate/manifests/train.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(kept["utterance_id"], "a")
            self.assertIn("rms_below_minus35_dbfs", kept["quality_review_flags"])
            self.assertEqual(kept["text"], "owó")
            self.assertEqual(report["splits"]["test"]["kept"], 0)
            for p in audio.iterdir():
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), originals[p.name])
            for p in manifests.iterdir():
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), source_hashes[p.name])
            for line in (root / "candidate/quality-review/items.jsonl").read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                self.assertEqual(item["review_status"], "not_reviewed")
                self.assertIsNone(item["keep_decision"])
            self.assertTrue((root / "candidate/quality-review/listen.html").is_file())
            with self.assertRaises(FileExistsError):
                candidate.build(manifests, root / "shards", root / "labels", root / "candidate", audio)


if __name__ == "__main__":
    unittest.main()
