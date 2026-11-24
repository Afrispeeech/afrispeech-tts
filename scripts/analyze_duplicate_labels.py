#!/usr/bin/env python3
"""Compare labels within exact decoded-audio duplicate groups; do not select/delete audio."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import unicodedata


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def without_tone_accents(text):
    # Diagnostic only: preserve underdots and other vowel distinctions.
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", text) if c not in {"\u0300", "\u0301"}))


def classify(members):
    speakers = {m["speaker_id"] for m in members}
    texts = {normalize(m["text"]) for m in members}
    if len(speakers) == 1 and len(texts) == 1:
        label = "same_speaker_same_transcript"
    elif len(speakers) > 1 and len(texts) == 1:
        label = "different_speaker_ids_same_transcript"
    elif len(speakers) == 1:
        label = "same_speaker_conflicting_transcripts"
    else:
        label = "different_speaker_ids_conflicting_transcripts"
    relation = "same_normalized_text"
    if len(texts) > 1:
        if len({without_tone_accents(t) for t in texts}) == 1:
            relation = "acute_grave_accents_only"
        elif len({normalize("".join(c for c in t if not unicodedata.category(c).startswith("P"))) for t in texts}) == 1:
            relation = "punctuation_only"
        else:
            relation = "other_text_difference"
    silence = all("digital_silence" in m["audit_flags"] for m in members)
    low = all("entire_file_below_minus40_dbfs" in m["audit_flags"] or "digital_silence" in m["audit_flags"] for m in members)
    action = "review_silence_or_low_level_audio" if low else (
        "consider_one_copy_after_quality_review" if label == "same_speaker_same_transcript" else "review_conflicting_labels")
    return {"classification": label, "speaker_id_count": len(speakers), "normalized_transcript_count": len(texts),
            "raw_transcript_count": len({m["raw_text"] for m in members}), "text_relation": relation,
            "all_digital_silence": silence, "all_below_minus40_dbfs": low,
            "recommended_action": action}


def analyze(manifest_dir, merged_dir, shard_root, output, sample_per_category=20, seed=20261123):
    manifest_dir, merged_dir, shard_root, output = map(Path, (manifest_dir, merged_dir, shard_root, output))
    if sample_per_category < 1 or not (merged_dir / "_SUCCESS").is_file():
        raise ValueError("Invalid sample size or incomplete merged audit")
    audit_summary = json.loads((merged_dir / "summary.json").read_text(encoding="utf-8"))
    groups, needed = [], set()
    duplicates = merged_dir / "decoded_duplicates.jsonl"
    with duplicates.open(encoding="utf-8") as stream:
        for line in stream:
            group = json.loads(line)
            ids = [m["utterance_id"] for m in group["members"]]
            if len(ids) < 2 or len(set(ids)) != len(ids) or needed.intersection(ids):
                raise ValueError("Repeated or invalid duplicate-group membership")
            needed.update(ids)
            groups.append(group)
    if len(groups) != audit_summary["decoded_duplicate_groups"]:
        raise ValueError("Duplicate-group count does not match merged report")
    metadata = {}
    for split in ("train", "validation", "test"):
        digest, count = hashlib.sha256(), 0
        with (manifest_dir / (split + ".jsonl")).open("rb") as stream:
            for line in stream:
                digest.update(line)
                count += 1
                row = json.loads(line)
                if row["utterance_id"] in needed:
                    if row["utterance_id"] in metadata or row["split"] != split:
                        raise ValueError("Duplicate metadata ID or wrong split")
                    metadata[row["utterance_id"]] = {k: row[k] for k in (
                        "utterance_id", "speaker_id", "split", "audio_path", "text", "raw_text")}
        if audit_summary["manifests"][split] != {"rows": count, "sha256": digest.hexdigest()}:
            raise ValueError("Source manifests differ from the audio audit")
    if set(metadata) != needed:
        raise ValueError("Missing metadata for a duplicate member")
    measured = set()
    for directory in sorted(shard_root.glob("shard-*")):
        if not (directory / "_SUCCESS").is_file():
            raise ValueError("Incomplete shard")
        with (directory / "records.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                ident = row["utterance_id"]
                if ident in needed:
                    if ident in measured or row["status"] != "decoded":
                        raise ValueError("Repeated/missing decoded measurement")
                    measured.add(ident)
                    metadata[ident].update(audit_flags=row["flags"], peak=row["peak"], rms_dbfs=row["rms_dbfs"],
                                          decoded_digest=row["decoded_float32_sha256"])
    if measured != needed:
        raise ValueError("Missing audio measurements for duplicate members")
    output.mkdir(parents=True, exist_ok=False)
    categories, category_rows, relations, actions = Counter(), Counter(), Counter(), Counter()
    silence = low = cross = raw_variants = extras = 0
    sample_buckets = {}
    with (output / "groups.jsonl").open("w", encoding="utf-8") as stream:
        for original in groups:
            members = [metadata[m["utterance_id"]] for m in original["members"]]
            if any(m["decoded_digest"] != original["digest"] for m in members):
                raise ValueError("Decoded group hash disagreement")
            details = classify(members)
            is_cross = len({m["split"] for m in members}) > 1
            if is_cross != original["cross_split"]:
                raise ValueError("Cross-split status disagreement")
            group = {"digest": original["digest"], "member_count": len(members), "cross_split": is_cross,
                     **details, "members": members}
            stream.write(json.dumps(group, ensure_ascii=False) + "\n")
            categories[details["classification"]] += 1
            category_rows[details["classification"]] += len(members)
            relations[details["text_relation"]] += 1
            actions[details["recommended_action"]] += 1
            silence += details["all_digital_silence"]
            low += details["all_below_minus40_dbfs"]
            cross += is_cross
            raw_variants += details["raw_transcript_count"] > 1
            extras += len(members) - 1
            sample_buckets.setdefault(details["classification"], []).append(group)
    rng, sample_count = random.Random(seed), 0
    with (output / "review_sample.jsonl").open("w", encoding="utf-8") as stream:
        for category in sorted(sample_buckets):
            choices = sorted(sample_buckets[category], key=lambda g: g["digest"])
            for group in rng.sample(choices, min(sample_per_category, len(choices))):
                item = dict(group, review_status="not_reviewed", accepted_speaker_id=None,
                            accepted_transcript=None, reviewer_id=None, notes="")
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                sample_count += 1
    summary = {"duplicate_groups": len(groups), "rows_in_groups": len(needed), "additional_copies": extras,
               "groups_by_classification": dict(categories), "rows_by_classification": dict(category_rows),
               "groups_by_text_relation": dict(relations), "recommended_actions": dict(actions),
               "all_silent_groups": silence, "all_low_level_groups": low, "cross_split_groups": cross,
               "groups_with_multiple_raw_transcripts": raw_variants,
               "review_sample_groups": sample_count, "review_seed": seed,
               "duplicate_report_sha256": hashlib.sha256(duplicates.read_bytes()).hexdigest(),
               "audio_modified": False, "labels_modified": False, "training_rows_removed": 0,
               "interpretation": "Different speaker IDs on identical decoded audio are label conflicts to inspect, not proof of speaker identity. Same text spoken by genuinely different audio is outside this duplicate report.",
               "text_comparison": "NFC, whitespace collapse, and case-folding; tone accents and underdots are retained. Accent-only and punctuation-only relations are diagnostics, not automatic corrections."}
    if extras != audit_summary["duplicate_rows_beyond_first"] or cross != audit_summary["cross_split_duplicate_groups"]:
        raise ValueError("Aggregate duplicate accounting mismatch")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "_SUCCESS").write_text("Label comparison complete; human review and data selection remain pending.\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-per-category", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(analyze(args.manifest_dir, args.merged_dir, args.shard_root, args.output, args.sample_per_category), indent=2))
