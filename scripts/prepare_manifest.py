#!/usr/bin/env python3
"""Build model-independent manifests from extracted NaijaVoices metadata.

Standard library only. This stage does not read, transform, or approve audio.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import unicodedata

LANGUAGES = {"yoruba": "yor", "igbo": "ibo", "hausa": "hau"}
REQUIRED = {"filename", "text", "speaker_id", "duration_sec"}


def normalize_text(raw):
    return " ".join(unicodedata.normalize("NFC", raw).split())


def text_key(text):
    return unicodedata.normalize("NFC", text.casefold())


def speaker_split(speaker, seed="afrispeech-v1"):
    bucket = int(hashlib.sha256((seed + ":" + speaker).encode()).hexdigest()[:16], 16) % 10000
    return "train" if bucket < 9000 else "validation" if bucket < 9500 else "test"


def prompt_split(text, seed="afrispeech-v1"):
    return speaker_split("prompt:" + text_key(text), seed)


def validate_row(row, minimum, maximum):
    if None in row or any(row.get(k) is None for k in REQUIRED):
        return "malformed_row"
    name = row["filename"].strip()
    if not name or name in {".", ".."} or "/" in name or "\\" in name or ":" in name:
        return "unsafe_filename"
    if Path(name).suffix.lower() != ".flac":
        return "unexpected_audio_extension"
    if not row["speaker_id"].strip():
        return "missing_speaker"
    if not row["text"].strip():
        return "empty_text"
    if any(unicodedata.category(c) in {"Cc", "Cs", "Cf"} and not c.isspace() for c in row["text"]):
        return "text_control_character"
    try:
        duration = float(row["duration_sec"])
    except (TypeError, ValueError):
        return "invalid_duration"
    if not math.isfinite(duration) or duration <= 0:
        return "invalid_duration"
    if not minimum <= duration <= maximum:
        return "duration_out_of_range"
    return None


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(metadata, audio_root, output, language, minimum=0.5, maximum=15.0, seed="afrispeech-v1", max_rows=None):
    metadata, audio_root, output = Path(metadata), Path(audio_root), Path(output)
    if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum <= 0 or maximum < minimum or (max_rows is not None and max_rows < 1):
        raise ValueError("Invalid duration limits or max_rows")
    if language not in LANGUAGES:
        raise ValueError("Unsupported source language")
    if not metadata.is_file() or not audio_root.is_dir():
        raise ValueError("Metadata file and audio directory must exist")
    output.mkdir(parents=True, exist_ok=False)
    splits = {key: [] for key in ("train", "validation", "test")}
    reasons, characters = Counter(), Counter()
    seen, rejects = set(), []
    input_rows = 0
    changed_text = 0
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="|")
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError("Metadata is missing required pipe-delimited columns")
        for row_number, row in enumerate(reader, 2):
            if max_rows is not None and input_rows >= max_rows:
                break
            input_rows += 1
            reason = validate_row(row, minimum, maximum)
            name = (row.get("filename") or "").strip()
            if reason is None and name in seen:
                reason = "duplicate_filename"
            if reason:
                reasons[reason] += 1
                rejects.append({"row_number": row_number, "filename": name, "reason": reason})
                continue
            seen.add(name)
            text = normalize_text(row["text"])
            changed_text += text != row["text"]
            speaker = "naijavoices:" + row["speaker_id"].strip()
            split = speaker_split(speaker, seed)
            splits[split].append({
                "utterance_id": "naijavoices:" + language + ":" + name,
                "source_dataset": "naijavoices", "source_row": row_number,
                "source_license": "CC-BY-NC-SA-4.0; consult source terms",
                "language": LANGUAGES[language], "language_name": language,
                "speaker_id": speaker, "audio_path": str(audio_root.resolve() / name),
                "raw_text": row["text"], "text": text,
                "duration_sec": float(row["duration_sec"]), "duration_source": "metadata",
                "split": split, "audio_validation": "pending",
                "text_annotation_status": "unverified", "tone_annotation_status": "unverified",
            })

    # Independently reserve prompt and speaker buckets. Retain only matching
    # assignments, preserving broad held-out speaker coverage on shared scripts.
    for split in ("train", "validation", "test"):
        kept = []
        for row in splits[split]:
            reason = "speaker_prompt_partition_mismatch" if prompt_split(row["text"], seed) != split else None
            if reason:
                reasons[reason] += 1
                rejects.append({"row_number": row["source_row"], "utterance_id": row["utterance_id"], "reason": reason})
            else:
                kept.append(row)
        splits[split] = kept

    summary = {}
    for split, rows in splits.items():
        for row in rows:
            characters.update(row["text"])
        write_jsonl(output / (split + ".jsonl"), rows)
        summary[split] = {"utterances": len(rows), "declared_hours": sum(r["duration_sec"] for r in rows) / 3600,
                          "speakers": len({r["speaker_id"] for r in rows})}
    speaker_sets = [{r["speaker_id"] for r in rows} for rows in splits.values()]
    text_sets = [{text_key(r["text"]) for r in rows} for rows in splits.values()]
    for groups in (speaker_sets, text_sets):
        for i in range(len(groups)):
            for j in range(i):
                if groups[i] & groups[j]:
                    raise RuntimeError("Split leakage detected")
    if sum(s["utterances"] for s in summary.values()) + sum(reasons.values()) != input_rows:
        raise RuntimeError("Row accounting failed")
    write_jsonl(output / "rejected.jsonl", rejects)
    (output / "characters.json").write_text(json.dumps(dict(sorted(characters.items())), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {"schema_version": 1, "language": language, "input_metadata": str(metadata.resolve()),
              "input_metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
              "audio_root": str(audio_root.resolve()), "input_rows": input_rows,
              "scope": "metadata_prefix" if max_rows is not None else "full_metadata",
              "split_policy": "independent_speaker_and_prompt_buckets_keep_matching_assignments",
              "max_rows": max_rows, "seed": seed, "duration_filter_sec": [minimum, maximum],
              "normalized_text_rows_before_split_filter": changed_text,
              "splits": summary, "rejected_rows": sum(reasons.values()), "rejection_reasons": dict(reasons),
              "checks": {"speaker_disjoint": True, "normalized_text_disjoint": True, "row_accounting": True},
              "audio_validation": "pending; use validate_audio_headers.py",
              "warnings": [split + " has fewer than 20 speakers" for split in ("validation", "test") if summary[split]["speakers"] < 20],
              "limitations": ["No audio decoding or content-hash deduplication", "No transcript/audio alignment or native-speaker tone validation", "Speaker and prompt buckets are each approximately 90/5/5; retaining matching assignments reduces data and does not produce 90/5/5 utterance proportions", "Do not combine per-language manifests without checking cross-language source/speaker/prompt overlap"]}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "_SUCCESS").write_text("metadata preparation complete; audio validation pending\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--language", choices=LANGUAGES, required=True)
    parser.add_argument("--min-duration", type=float, default=0.5)
    parser.add_argument("--max-duration", type=float, default=15.0)
    parser.add_argument("--seed", default="afrispeech-v1")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    report = prepare(args.metadata, args.audio_root, args.output, args.language,
                     args.min_duration, args.max_duration, args.seed, args.max_rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
