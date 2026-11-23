#!/usr/bin/env python3
"""Prepare a reproducible speaker-diverse review pack; never invent review labels."""
import argparse
import json
from pathlib import Path
import random


def build(manifest_dir, output, per_split=30, seed=20261123):
    manifest_dir, output = Path(manifest_dir), Path(output)
    if per_split < 1 or not (manifest_dir / "_SUCCESS").is_file():
        raise ValueError("Invalid sample count or incomplete manifests")
    output.mkdir(parents=True, exist_ok=False)
    rng, count, summary = random.Random(seed), 0, {}
    with (output / "items.jsonl").open("w", encoding="utf-8") as stream:
        for split in ("train", "validation", "test"):
            speakers, counts = {}, {}
            with (manifest_dir / (split + ".jsonl")).open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    speaker = row["speaker_id"]
                    counts[speaker] = counts.get(speaker, 0) + 1
                    if rng.randrange(counts[speaker]) == 0:
                        speakers[speaker] = row
            selected = rng.sample(sorted(speakers), min(per_split, len(speakers)))
            for speaker in selected:
                row = speakers[speaker]
                item = {k: row[k] for k in ("utterance_id", "speaker_id", "split", "audio_path", "raw_text", "text", "language")}
                item.update(review_status="not_reviewed", reviewer_id=None,
                            transcript_correct=None, tone_correct=None, recording_usable=None,
                            corrected_transcript=None, notes="")
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                count += 1
            summary[split] = {"items": len(selected), "available_speakers": len(speakers)}
    result = {"seed": seed, "per_split": per_split, "items": count, "splits": summary,
              "status": "awaiting_native_speaker_review", "audio_copied": False,
              "sampling": "Uniform speakers per split, one reservoir-sampled utterance per selected speaker. This is not a curated minimal-pair benchmark."}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-split", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    print(json.dumps(build(args.manifest_dir, args.output, args.per_split, args.seed), indent=2))
