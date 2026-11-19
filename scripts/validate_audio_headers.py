#!/usr/bin/env python3
"""Sample FLAC STREAMINFO headers; this does not decode audio or certify quality."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random


def flac_info(path):
    with Path(path).open("rb") as stream:
        if stream.read(4) != b"fLaC":
            raise ValueError("not_native_flac")
        header = stream.read(4)
        if len(header) != 4 or header[0] & 127 != 0 or int.from_bytes(header[1:], "big") != 34:
            raise ValueError("invalid_streaminfo_header")
        info = stream.read(34)
        if len(info) != 34:
            raise ValueError("truncated_streaminfo")
        packed = int.from_bytes(info[10:18], "big")
        sample_rate, channels = packed >> 44, ((packed >> 41) & 7) + 1
        bits, samples = ((packed >> 36) & 31) + 1, packed & ((1 << 36) - 1)
        if sample_rate <= 0 or samples <= 0:
            raise ValueError("invalid_or_unknown_stream_duration")
        return {"sample_rate": sample_rate, "channels": channels, "bits_per_sample": bits,
                "samples": samples, "duration_sec": samples / sample_rate}


def audit(manifest_dir, output, per_split=30, seed=20261118, tolerance=0.1):
    manifest_dir, output = Path(manifest_dir), Path(output)
    if per_split < 1 or tolerance < 0:
        raise ValueError("Invalid sample size or duration tolerance")
    if not (manifest_dir / "_SUCCESS").is_file():
        raise ValueError("Manifest directory is incomplete")
    if output.exists():
        raise FileExistsError(output)
    rng, results = random.Random(seed), []
    populations = {}
    for split in ("train", "validation", "test"):
        selected, population = [], 0
        with (manifest_dir / (split + ".jsonl")).open(encoding="utf-8") as stream:
            for population, line in enumerate(stream, 1):
                if len(selected) < per_split:
                    selected.append(json.loads(line))
                else:
                    index = rng.randrange(population)
                    if index < per_split:
                        selected[index] = json.loads(line)
        populations[split] = population
        for row in selected:
            result = {"utterance_id": row["utterance_id"], "split": split, "audio_path": row["audio_path"]}
            try:
                info = flac_info(row["audio_path"])
                delta = abs(info["duration_sec"] - row["duration_sec"])
                result.update(info, duration_delta_sec=delta,
                              status="ok" if delta <= tolerance else "duration_mismatch")
            except (OSError, ValueError) as error:
                result.update(status="header_error", error=type(error).__name__ + ": " + str(error))
            results.append(result)
    report = {"scope": "seeded_reservoir_sample_of_flac_headers_only", "seed": seed,
              "requested_per_split": per_split, "population_rows": populations,
              "sampled_files": len(results), "duration_tolerance_sec": tolerance,
              "status_counts": dict(Counter(r["status"] for r in results)),
              "sample_rates": dict(Counter(str(r["sample_rate"]) for r in results if "sample_rate" in r)),
              "channels": dict(Counter(str(r["channels"]) for r in results if "channels" in r)),
              "results": results,
              "limitations": "A valid header does not establish full-file integrity, audio quality, transcript correctness, or tone accuracy."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-split", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--duration-tolerance", type=float, default=0.1)
    args = parser.parse_args()
    report = audit(args.manifest_dir, args.output, args.per_split, args.seed, args.duration_tolerance)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    if any(row["status"] != "ok" for row in report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
