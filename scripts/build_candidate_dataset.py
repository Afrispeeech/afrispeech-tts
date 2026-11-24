#!/usr/bin/env python3
"""Create reversible candidate manifests and a listening pack; never edit source audio."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess

from audit_audio import measure
from analyze_duplicate_labels import normalize


def check_source(path, allowed_root):
    resolved = Path(path).resolve(strict=True)
    resolved.relative_to(Path(allowed_root).resolve(strict=True))
    return resolved


def retry_failure(record, allowed_root, metadata_duration):
    row = dict(record, duration_sec=metadata_duration)
    retry = measure(row, allowed_root)
    result = {"utterance_id": record["utterance_id"], "original_error": record.get("error"),
              "retry": retry, "independent_decoder": "unavailable"}
    try:
        path = check_source(record["audio_path"], allowed_root)
        result["file_bytes"] = path.stat().st_size
        with path.open("rb") as stream:
            result["signature_hex"] = stream.read(16).hex()
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            test = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-f", "null", "-"],
                                  capture_output=True, text=True, timeout=30)
            result["independent_decoder"] = {"name": "ffmpeg", "exit_code": test.returncode, "stderr": test.stderr[:2000]}
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        result["inspection_error"] = type(error).__name__ + ": " + str(error)
    return result


def build(manifest_dir, shard_root, label_dir, output, allowed_root, sample_size=8, seed=20261123):
    manifest_dir, shard_root, label_dir, output = map(Path, (manifest_dir, shard_root, label_dir, output))
    if sample_size < 1:
        raise ValueError("Sample size must be positive")
    for directory in (manifest_dir, shard_root / "merged", label_dir):
        if not (directory / "_SUCCESS").is_file():
            raise ValueError("Required upstream stage is incomplete")
    merged = json.loads((shard_root / "merged/summary.json").read_text(encoding="utf-8"))
    labels = json.loads((label_dir / "summary.json").read_text(encoding="utf-8"))
    if merged["cross_split_duplicate_groups"] or labels["cross_split_groups"]:
        raise ValueError("Resolve cross-split duplicates before candidate selection")
    group_file = label_dir / "groups.jsonl"
    remove, conflicting, representatives, members_seen = {}, set(), {}, set()
    group_count = 0
    with group_file.open(encoding="utf-8") as stream:
        for line in stream:
            group = json.loads(line)
            members = group["members"]
            ids = sorted(m["utterance_id"] for m in members)
            if len(ids) < 2 or len(set(ids)) != len(ids) or members_seen.intersection(ids):
                raise ValueError("Invalid duplicate membership")
            members_seen.update(ids)
            group_count += 1
            if group["classification"] == "same_speaker_same_transcript":
                if len({m["speaker_id"] for m in members}) != 1 or len({normalize(m["text"]) for m in members}) != 1:
                    raise ValueError("Label-consistent group contains conflicting labels")
                representatives[group["digest"]] = ids[0]
                for ident in ids[1:]:
                    remove[ident] = {"kept_id": ids[0], "digest": group["digest"]}
            else:
                conflicting.update(ids)
    if group_count != labels["duplicate_groups"]:
        raise ValueError("Duplicate group accounting mismatch")
    representative_ids = set(representatives.values())
    output.mkdir(parents=True, exist_ok=False)
    manifests = output / "manifests"
    manifests.mkdir()
    review_dir = output / "quality-review"
    (review_dir / "audio").mkdir(parents=True)
    db = sqlite3.connect(output / "selection.sqlite")
    db.execute("PRAGMA cache_size=-32768")
    db.execute("CREATE TABLE audit(id TEXT PRIMARY KEY, record TEXT)")
    audit_count = 0
    try:
        for directory in sorted(shard_root.glob("shard-*")):
            if not (directory / "_SUCCESS").exists():
                raise ValueError("Incomplete audit shard")
            with (directory / "records.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    db.execute("INSERT INTO audit VALUES (?,?)", (record["utterance_id"], line))
                    audit_count += 1
            db.commit()
        if audit_count != merged["files"]:
            raise ValueError("Audit row count mismatch")
        # Separate random streams make each flag reservoir reproducible regardless
        # of which other flags are present.
        reservoirs, populations, rngs = {}, Counter(), {}
        excluded_reasons, retained_flags, split_reports, retries = Counter(), Counter(), {}, []
        processed, matched_duplicates = 0, set()
        with (output / "excluded.jsonl").open("w", encoding="utf-8") as exclusions:
            for split in ("train", "validation", "test"):
                digest, source_rows, kept, hours = hashlib.sha256(), 0, 0, 0.0
                speakers, kept_digest = set(), hashlib.sha256()
                with (manifest_dir / (split + ".jsonl")).open("rb") as source, (manifests / (split + ".jsonl")).open("wb") as destination:
                    for line in source:
                        digest.update(line)
                        source_rows += 1
                        row = json.loads(line)
                        ident = row["utterance_id"]
                        fetched = db.execute("SELECT record FROM audit WHERE id=?", (ident,)).fetchone()
                        if fetched is None:
                            raise ValueError("Missing audit row")
                        measured = json.loads(fetched[0])
                        if row["split"] != split or measured["split"] != split or measured["audio_path"] != row["audio_path"]:
                            raise ValueError("Audit/manifest mismatch")
                        if ident in remove or ident in conflicting or ident in representative_ids:
                            matched_duplicates.add(ident)
                        reason = None
                        if measured["status"] == "error":
                            retry = retry_failure(measured, allowed_root, row["duration_sec"])
                            retries.append(retry)
                            reason = "confirmed_read_decode_failure" if retry["retry"]["status"] == "error" else "prior_decode_failure_pending_resolution"
                        elif measured["status"] != "decoded":
                            raise ValueError("Unexpected audit status")
                        elif "digital_silence" in measured["flags"]:
                            reason = "digital_silence"
                        elif ident in conflicting:
                            reason = "unresolved_duplicate_label_conflict"
                        elif ident in remove:
                            if measured["decoded_float32_sha256"] != remove[ident]["digest"]:
                                raise ValueError("Duplicate hash disagreement")
                            reason = "label_consistent_exact_duplicate"
                        if reason:
                            exclusion = {"utterance_id": ident, "split": split, "reason": reason}
                            if ident in remove:
                                exclusion.update(remove[ident])
                            exclusions.write(json.dumps(exclusion) + "\n")
                            excluded_reasons[reason] += 1
                        else:
                            row.update(audio_validation="full_file_decoded_stage2",
                                       candidate_status="pending_linguistic_and_quality_review",
                                       quality_review_flags=measured["flags"])
                            encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                            destination.write(encoded)
                            kept_digest.update(encoded)
                            kept += 1
                            hours += row["duration_sec"] / 3600
                            speakers.add(row["speaker_id"])
                            retained_flags.update(measured["flags"])
                            categories = measured["flags"] or ["unflagged_control"]
                            for category in categories:
                                populations[category] += 1
                                reservoir = reservoirs.setdefault(category, [])
                                rng = rngs.setdefault(category, random.Random(str(seed) + ":" + category))
                                sample = {"utterance_id": ident, "split": split, "audio_path": row["audio_path"],
                                          "text": row["text"], "raw_text": row["raw_text"],
                                          "metrics": {k: measured.get(k) for k in ("peak", "rms_dbfs", "near_full_scale_fraction", "leading_low_level_sec", "trailing_low_level_sec", "low_level_frame_fraction")},
                                          "flags": measured["flags"]}
                                if len(reservoir) < sample_size:
                                    reservoir.append(sample)
                                else:
                                    index = rng.randrange(populations[category])
                                    if index < sample_size:
                                        reservoir[index] = sample
                        processed += 1
                if merged["manifests"][split] != {"rows": source_rows, "sha256": digest.hexdigest()}:
                    raise ValueError("Source manifest changed after the audit")
                split_reports[split] = {"source_rows": source_rows, "kept": kept, "declared_hours": hours,
                                        "speakers": len(speakers), "sha256": kept_digest.hexdigest()}
        if matched_duplicates != members_seen or processed != audit_count:
            raise ValueError("Selection coverage mismatch")
        selected = {}
        for category, reservoir in reservoirs.items():
            for sample in reservoir:
                item = selected.setdefault(sample["utterance_id"], dict(sample, sampling_categories=[]))
                item["sampling_categories"].append(category)
        pages = []
        for ident in sorted(selected):
            item = selected[ident]
            path = check_source(item["audio_path"], allowed_root)
            name = hashlib.sha256(ident.encode()).hexdigest()[:20] + path.suffix
            shutil.copyfile(path, review_dir / "audio" / name)
            item.update(review_audio="audio/" + name, review_status="not_reviewed",
                        audible_clipping=None, excessive_pauses=None, intelligibility=None,
                        keep_decision=None, reviewer_id=None, notes="")
            title = html.escape(", ".join(item["sampling_categories"]))
            pages.append('<section><h2>' + title + '</h2><p>' + html.escape(item["text"]) +
                         '</p><audio controls preload="none" src="audio/' + name + '"></audio><pre>' +
                         html.escape(json.dumps(item["metrics"], indent=2)) + '</pre><small>' + html.escape(ident) + '</small></section>')
        with (review_dir / "items.jsonl").open("w", encoding="utf-8") as stream:
            for item in selected.values():
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        (review_dir / "listen.html").write_text(
            '<!doctype html><html><meta charset="utf-8"><title>Audio quality review</title>'
            '<style>body{max-width:850px;margin:32px auto;font:16px system-ui;padding:0 20px}section{border-top:1px solid #bbb;padding:20px 0}h2{font-size:18px}pre{background:#f3f3f3;padding:12px}audio{width:100%}</style>'
            '<h1>Candidate audio quality sample</h1><p>Review pending. Numerical flags are not automatic rejection rules. Listen at a comfortable, consistent volume. Record judgments in items.jsonl; this page does not save answers.</p>' +
            ''.join(pages) + '</html>', encoding="utf-8")
        (output / "failed_file_investigation.json").write_text(json.dumps(retries, indent=2) + "\n", encoding="utf-8")
        report = {"source_rows": processed, "splits": split_reports, "excluded_rows": sum(excluded_reasons.values()),
                  "exclusion_reasons": dict(excluded_reasons), "retained_quality_flags": dict(retained_flags),
                  "failure_recheck_statuses": dict(Counter(r["retry"]["status"] for r in retries)),
                  "failure_error_types": dict(Counter(r["retry"].get("error_type", "none") for r in retries)),
                  "review_items": len(selected), "review_populations": dict(populations),
                  "sample_per_category": sample_size, "seed": seed, "listening_review_status": "pending",
                  "original_audio_modified": False, "original_manifests_modified": False,
                  "quality_flags_used_for_automatic_exclusion": ["digital_silence (all decoded samples zero)"],
                  "duplicate_policy": "Only label-consistent exact decoded duplicates; retain lexicographically smallest utterance ID. Other label conflicts are quarantined.",
                  "read_failure_policy": "Original failures are quarantined; successful retries still require resolution before reinstatement.",
                  "linguistic_review": "pending; candidates are not certified training-ready"}
        if sum(s["kept"] for s in split_reports.values()) + report["excluded_rows"] != processed:
            raise ValueError("Row accounting mismatch")
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (manifests / "_SUCCESS").write_text("Candidate selection complete; linguistic and quality review pending.\n")
        (output / "_SUCCESS").write_text("Candidate dataset and listening sample ready. No source files changed.\n")
        return report
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allowed-audio-root", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(build(args.manifest_dir, args.shard_root, args.label_dir, args.output, args.allowed_audio_root, args.sample_size), indent=2))
