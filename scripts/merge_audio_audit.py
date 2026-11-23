#!/usr/bin/env python3
"""Verify complete shard coverage and summarize decoded duplicates using SQLite."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3


def merge(manifest_dir, shard_root, output):
    manifest_dir, shard_root, output = map(Path, (manifest_dir, shard_root, output))
    summaries = []
    for directory in sorted(shard_root.glob("shard-*")):
        if not (directory / "_SUCCESS").is_file():
            raise ValueError("Incomplete shard: " + directory.name)
        report = json.loads((directory / "summary.json").read_text())
        if report["scope"] != "full_shard":
            raise ValueError("Pilot results cannot certify full coverage")
        summaries.append((directory, report))
    if not summaries:
        raise ValueError("No completed shards")
    first = summaries[0][1]
    count = first["num_shards"]
    if len(summaries) != count or {r["shard_index"] for _, r in summaries} != set(range(count)):
        raise ValueError("Missing or repeated shard indices")
    for _, report in summaries:
        for key in ("num_shards", "manifests", "software", "measurement_policy", "digest_policy"):
            if report[key] != first[key]:
                raise ValueError("Inconsistent shard provenance: " + key)
    output.mkdir(parents=True, exist_ok=False)
    db = sqlite3.connect(output / "coverage.sqlite")
    db.execute("CREATE TABLE expected (id TEXT PRIMARY KEY, split TEXT, path TEXT)")
    db.execute("CREATE TABLE actual (id TEXT PRIMARY KEY, split TEXT, path TEXT, digest TEXT)")
    statuses, flags, rates = Counter(), Counter(), Counter()
    try:
        for split in ("train", "validation", "test"):
            digest, rows = hashlib.sha256(), 0
            with (manifest_dir / (split + ".jsonl")).open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    row = json.loads(line)
                    db.execute("INSERT INTO expected VALUES (?,?,?)", (row["utterance_id"], split, row["audio_path"]))
                    rows += 1
            if first["manifests"][split] != {"rows": rows, "sha256": digest.hexdigest()}:
                raise ValueError("Source manifests changed")
        db.commit()
        for directory, report in summaries:
            rows, shard_status, shard_flags, shard_rates = 0, Counter(), Counter(), Counter()
            with (directory / "records.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["status"] not in {"decoded", "error"}:
                        raise ValueError("Unexpected audit status")
                    db.execute("INSERT INTO actual VALUES (?,?,?,?)", (
                        row["utterance_id"], row["split"], row["audio_path"],
                        row.get("decoded_float32_sha256") if row["status"] == "decoded" else None))
                    shard_status[row["status"]] += 1
                    shard_flags.update(row["flags"])
                    if "sample_rate" in row:
                        shard_rates[str(row["sample_rate"])] += 1
                    rows += 1
            if rows != report["processed"] or dict(shard_status) != report["status_counts"] or dict(shard_flags) != report["flag_counts"] or dict(shard_rates) != report["sample_rates"]:
                raise ValueError("Shard accounting mismatch")
            statuses.update(shard_status)
            flags.update(shard_flags)
            rates.update(shard_rates)
            db.commit()
        missing = db.execute("SELECT COUNT(*) FROM expected e LEFT JOIN actual a ON a.id=e.id WHERE a.id IS NULL").fetchone()[0]
        unexpected = db.execute("SELECT COUNT(*) FROM actual a LEFT JOIN expected e ON e.id=a.id WHERE e.id IS NULL OR a.split!=e.split OR a.path!=e.path").fetchone()[0]
        if missing or unexpected:
            raise ValueError("Audit coverage does not match source manifests")
        db.execute("CREATE INDEX digest_idx ON actual(digest)")
        groups = cross = duplicate_rows = 0
        with (output / "decoded_duplicates.jsonl").open("w", encoding="utf-8") as stream:
            for digest, n, split_count in db.execute("SELECT digest,COUNT(*),COUNT(DISTINCT split) FROM actual WHERE digest IS NOT NULL GROUP BY digest HAVING COUNT(*)>1"):
                members = [{"utterance_id": i, "split": s} for i, s in db.execute("SELECT id,split FROM actual WHERE digest=? ORDER BY id", (digest,))]
                stream.write(json.dumps({"digest": digest, "cross_split": split_count > 1, "members": members}) + "\n")
                groups += 1
                cross += split_count > 1
                duplicate_rows += n - 1
        summary = {"scope": "full_manifest_coverage", "shards": count,
                   "files": sum(statuses.values()), "status_counts": dict(statuses), "flag_counts": dict(flags),
                   "sample_rates": dict(rates), "manifests": first["manifests"], "software": first["software"],
                   "coverage": {"missing": missing, "unexpected_or_mismatched": unexpected},
                   "decoded_duplicate_groups": groups, "cross_split_duplicate_groups": cross,
                   "duplicate_rows_beyond_first": duplicate_rows,
                   "measurement_policy": first["measurement_policy"], "digest_policy": first["digest_policy"],
                   "native_review": "not performed by this tool", "audio_modified": False}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (output / "_SUCCESS").write_text("Coverage verified; review errors, flags, and duplicates before selecting training data.\n")
        return summary
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(merge(args.manifest_dir, args.shard_root, args.output), indent=2))
