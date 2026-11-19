import csv
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest


def load(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = load("prepare_manifest")
audio = load("validate_audio_headers")


class DataPreparationTests(unittest.TestCase):
    def test_normalization_preserves_tone_and_vowel_distinctions(self):
        self.assertEqual(prep.normalize_text("  o\u0323\u0301\t wo\u0300  "), "ọ́ wò")
        self.assertNotEqual(prep.text_key("owó"), prep.text_key("òwò"))
        self.assertNotEqual(prep.text_key("ẹ"), prep.text_key("e"))

    def test_rejects_traversal_nonfinite_duration_and_hidden_controls(self):
        row = {"filename": "x.flac", "speaker_id": "a", "text": "text", "duration_sec": "2"}
        for field, value, expected in [
            ("filename", "../secret.flac", "unsafe_filename"),
            ("filename", "C:\\secret.flac", "unsafe_filename"),
            ("duration_sec", "nan", "invalid_duration"),
            ("duration_sec", "inf", "invalid_duration"),
            ("text", "hidden\u202etext", "text_control_character"),
        ]:
            with self.subTest(field=field, value=value):
                self.assertEqual(prep.validate_row(dict(row, **{field: value}), 0.5, 15), expected)

    def test_split_leakage_duplicate_accounting_and_reproducibility(self):
        speakers = {}
        for i in range(1000):
            speaker = "speaker" + str(i)
            speakers.setdefault(prep.speaker_split("naijavoices:" + speaker), speaker)
            if len(speakers) == 3:
                break
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "audio").mkdir()
            metadata = root / "metadata.csv"
            prompts = {}
            for i in range(1000):
                text = "owó òwò " + str(i)
                prompts.setdefault(prep.prompt_split(text), text)
                if len(prompts) == 3:
                    break
            rows = [
                ["a.flac", prompts["train"], speakers["train"], "2"],
                ["b.flac", prompts["train"], speakers["test"], "2"],
                ["c.flac", prompts["test"], speakers["test"], "2"],
                ["d.flac", prompts["test"], speakers["validation"], "2"],
                ["e.flac", prompts["validation"], speakers["validation"], "2"],
                ["a.flac", "duplicate filename", speakers["train"], "2"],
                ["../x.flac", "unsafe", speakers["train"], "2"],
                ["f.flac", "bad duration", speakers["train"], "nan"],
            ]
            with metadata.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="|")
                writer.writerow(["filename", "text", "speaker_id", "duration_sec"])
                writer.writerows(rows)
            first = prep.prepare(metadata, root / "audio", root / "first", "yoruba")
            prep.prepare(metadata, root / "audio", root / "second", "yoruba")
            self.assertEqual(first["input_rows"], 8)
            self.assertEqual(first["rejected_rows"], 5)
            self.assertEqual(first["splits"]["train"]["utterances"], 1)
            self.assertEqual(first["splits"]["validation"]["utterances"], 1)
            self.assertEqual(first["splits"]["test"]["utterances"], 1)
            self.assertTrue(all(first["checks"].values()))
            for split in ["train", "validation", "test"]:
                self.assertEqual((root / "first" / (split + ".jsonl")).read_bytes(),
                                 (root / "second" / (split + ".jsonl")).read_bytes())
            with self.assertRaises(FileExistsError):
                prep.prepare(metadata, root / "audio", root / "first", "yoruba")

    def test_flac_header_duration_channels_and_truncation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.flac"
            packed = (24000 << 44) | ((2 - 1) << 41) | ((16 - 1) << 36) | 48000
            info = bytearray(34)
            info[10:18] = packed.to_bytes(8, "big")
            path.write_bytes(b"fLaC" + bytes([128, 0, 0, 34]) + info)
            result = audio.flac_info(path)
            self.assertEqual(result["sample_rate"], 24000)
            self.assertEqual(result["channels"], 2)
            self.assertEqual(result["duration_sec"], 2.0)
            path.write_bytes(path.read_bytes()[:20])
            with self.assertRaisesRegex(ValueError, "truncated"):
                audio.flac_info(path)


if __name__ == "__main__":
    unittest.main()
