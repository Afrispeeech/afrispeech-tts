#!/usr/bin/env python3
"""Read entire audio files and record integrity/level measurements without editing them."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import soundfile as sf

SPLITS = ("train", "validation", "test")


def measure(row, allowed_root, duration_tolerance=0.1):
    result = {k: row[k] for k in ("utterance_id", "split", "speaker_id", "audio_path")}
    result.update(status="error", flags=[])
    try:
        path = Path(row["audio_path"]).resolve(strict=True)
        path.relative_to(Path(allowed_root).resolve(strict=True))
        digest = hashlib.sha256()
        frames = samples = clips = low_frames = 0
        total = squares = peak = 0.0
        first_active = last_active = None
        with sf.SoundFile(path) as stream:
            sr, channels, expected = stream.samplerate, stream.channels, len(stream)
            if sr <= 0 or channels <= 0 or expected <= 0:
                raise ValueError("invalid_audio_dimensions")
            result.update(sample_rate=sr, channels=channels, header_frames=expected,
                          format=stream.format, subtype=stream.subtype, file_bytes=path.stat().st_size)
            digest.update(json.dumps([sr, channels], separators=(",", ":")).encode() + b"\n")
            for block in stream.blocks(blocksize=65536, dtype="float32", always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError("nonfinite_samples")
                magnitude = np.abs(block)
                peak = max(peak, float(magnitude.max(initial=0)))
                clips += int(np.count_nonzero(magnitude >= 0.999))
                active = np.max(magnitude, axis=1) > 0.01
                positions = np.flatnonzero(active)
                if positions.size:
                    if first_active is None:
                        first_active = frames + int(positions[0])
                    last_active = frames + int(positions[-1])
                low_frames += int(np.count_nonzero(~active))
                total += float(np.sum(block, dtype=np.float64))
                squares += float(np.sum(np.square(block.astype(np.float64)), dtype=np.float64))
                samples += block.size
                frames += len(block)
                digest.update(np.asarray(block, dtype="<f4").tobytes(order="C"))
            if frames != expected or frames <= 0:
                raise ValueError("decoded_frame_count_mismatch")
        duration = frames / sr
        rms = math.sqrt(squares / samples)
        leading = duration if first_active is None else first_active / sr
        trailing = duration if last_active is None else (frames - last_active - 1) / sr
        flags = []
        if abs(duration - row["duration_sec"]) > duration_tolerance:
            flags.append("metadata_duration_mismatch")
        if channels != 1:
            flags.append("not_mono")
        if peak == 0:
            flags.append("digital_silence")
        elif first_active is None:
            flags.append("entire_file_below_minus40_dbfs")
        if clips / samples >= 0.001:
            flags.append("near_full_scale_samples_ge_0.1pct")
        if leading > 0.5 or trailing > 0.5:
            flags.append("edge_low_level_over_0.5s")
        if rms and 20 * math.log10(rms) < -35:
            flags.append("rms_below_minus35_dbfs")
        if abs(total / samples) > 0.02:
            flags.append("dc_offset_over_0.02")
        result.update(status="decoded", flags=flags, decoded_frames=frames,
                      duration_sec=duration, metadata_duration_delta_sec=abs(duration - row["duration_sec"]),
                      peak=peak, rms_dbfs=20 * math.log10(rms) if rms else None,
                      dc_offset=total / samples, near_full_scale_fraction=clips / samples,
                      low_level_frame_fraction=low_frames / frames,
                      leading_low_level_sec=leading, trailing_low_level_sec=trailing,
                      decoded_float32_sha256=digest.hexdigest())
    except (OSError, ValueError, RuntimeError) as error:
        result.update(error_type=type(error).__name__, error=str(error))
    return result


def manifest_tasks(manifest_dir, shard_index, num_shards, limit, provenance):
    index = selected = 0
    for split in SPLITS:
        path = Path(manifest_dir) / (split + ".jsonl")
        digest, count = hashlib.sha256(), 0
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                count += 1
                if index % num_shards == shard_index and (limit is None or selected < limit):
                    row = json.loads(line)
                    if row["split"] != split:
                        raise ValueError("Manifest split disagrees with filename")
                    selected += 1
                    yield {k: row[k] for k in ("utterance_id", "split", "speaker_id", "audio_path", "duration_sec")}
                index += 1
        provenance[split] = {"rows": count, "sha256": digest.hexdigest()}


def audit(manifest_dir, output, allowed_root, shard_index=0, num_shards=1, workers=2, limit=None):
    if not 0 <= shard_index < num_shards or workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Invalid shard, worker, or limit parameters")
    manifest_dir, output = Path(manifest_dir), Path(output)
    if not (manifest_dir / "_SUCCESS").is_file():
        raise ValueError("Metadata preparation is incomplete")
    output.mkdir(parents=True, exist_ok=False)
    started, provenance = time.monotonic(), {}
    status, flags, rates = Counter(), Counter(), Counter()
    count = 0
    tasks = iter(manifest_tasks(manifest_dir, shard_index, num_shards, limit, provenance))
    with (output / "records.jsonl").open("w", encoding="utf-8") as records, ProcessPoolExecutor(max_workers=workers) as pool:
        pending = set()
        exhausted = False
        while pending or not exhausted:
            while len(pending) < workers * 4 and not exhausted:
                try:
                    row = next(tasks)
                except StopIteration:
                    exhausted = True
                else:
                    pending.add(pool.submit(measure, row, str(allowed_root)))
            if not pending:
                continue
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                records.write(json.dumps(result, ensure_ascii=False) + "\n")
                count += 1
                status[result["status"]] += 1
                flags.update(result["flags"])
                if "sample_rate" in result:
                    rates[str(result["sample_rate"])] += 1
                if count % 1000 == 0:
                    records.flush()
                    print(json.dumps({"processed": count, "elapsed_sec": round(time.monotonic() - started, 1)}), flush=True)
    total = sum(v["rows"] for v in provenance.values())
    expected = len(range(shard_index, total, num_shards))
    if count != (min(expected, limit) if limit is not None else expected):
        raise RuntimeError("Shard row accounting failed")
    summary = {"schema_version": 1, "scope": "limited_pilot" if limit is not None else "full_shard",
               "shard_index": shard_index, "num_shards": num_shards, "limit": limit,
               "processed": count, "status_counts": dict(status), "flag_counts": dict(flags),
               "sample_rates": dict(rates), "manifests": provenance,
               "elapsed_sec": time.monotonic() - started,
               "software": {"numpy": np.__version__, "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__},
               "measurement_policy": "Flags are review cues, not validated speech-quality exclusion rules. Low-level amplitude is not VAD or SNR. RMS is not LUFS.",
               "digest_policy": "SHA256 of sample-rate/channel preamble plus decoded little-endian float32 samples; not an original-file checksum or perceptual duplicate test.",
               "limitations": "Full reads and frame counts do not independently verify FLAC MD5, transcript alignment, tone correctness, or perceptual quality."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "_SUCCESS").write_text("Audit complete; inspect per-file errors and flags.\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allowed-audio-root", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest_dir, args.output, args.allowed_audio_root,
                           args.shard_index, args.num_shards, args.workers, args.limit), indent=2))
