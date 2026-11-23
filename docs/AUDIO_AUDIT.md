# Audio decoding and review: stage 2

This stage reads complete audio files and records measurements. It never edits,
resamples, normalizes, trims, or deletes source audio, and does not start training.
It uses NumPy, SoundFile, and libsndfile; versions are recorded in every shard.

## Environment

```bash
python3 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r requirements-audit.txt
.venv-audit/bin/python -m unittest discover -s tests -v
```

Use a dedicated environment rather than altering the YarnGPT or other model
environments. NumPy pins account for the older system Python on HiPerGator.

## Pilot before full audit

```bash
.venv-audit/bin/python scripts/audit_audio.py \
  --manifest-dir /path/to/manifests \
  --allowed-audio-root /path/to/original/audio \
  --output /path/to/new-pilot-directory --limit 1000 --workers 2
```

The audio path must resolve inside the approved source directory. Recordings are
decoded in blocks with bounded worker queues. Each result includes read errors,
decoded and declared frame counts, measured duration, channels, sample rate,
peak, whole-file RMS, DC offset, near-full-scale sample fraction, and leading,
trailing, and total low-level frames. Errors are records in a successfully
completed audit, not a reason to silently skip a file. Infrastructure failures
stop the shard and prevent its success marker.

## Meaning of measurements

Review flags use provisional thresholds: sample amplitude at least 0.999 for
0.1% of samples; low-level frames with every channel at most 0.01 (-40 dBFS);
edge low-level sections over 0.5 seconds; whole-file RMS below -35 dBFS; DC
offset above 0.02; and metadata duration disagreement over 0.1 seconds.
Digital silence and completely low-level recordings receive separate flags.

These are **review cues**, not validated automatic rejection rules. Low-level
amplitude is not speech activity detection, background noise estimation, or SNR.
RMS is not integrated loudness/LUFS. Accent, lexical tone, and pronunciation
cannot be judged from these numerical thresholds. Readability and frame counts
do not independently certify the FLAC MD5 or every possible form of corruption.

## Full run and merge

`audit_yoruba.slurm` divides the complete manifest stream into 16 shards, running
at most four two-worker tasks concurrently. Set `MANIFEST_DIR`, `AUDIT_ROOT`,
`SOURCE_AUDIO_ROOT`, and `AUDIT_PYTHON`; create a new output/log directory, then
submit from the repository root. This requests CPUs only.

Submit `merge_yoruba_audit.slurm` with `--dependency=afterok:<array-job-id>` and
the same exported variables. The merge requires every full shard, consistent
manifest hashes and software versions, exact utterance/path/split coverage, and
consistent accounting. Limited pilots cannot be merged as a complete audit.

The merge writes aggregate results, a local SQLite coverage index, and decoded
duplicate groups. The hash includes sample rate, channels, and decoded
little-endian float32 samples. It detects identical canonical decoded signals,
not perceptual or near duplicates, and is not an original-file checksum. It is
also not an exact integer-PCM hash for signals wider than float32 precision.
Any cross-split duplicate group must be resolved before benchmark use. No
recordings are automatically removed or split assignments changed.

## Native-speaker review

`build_native_review.py` uniformly samples speakers separately in each split,
then selects one random utterance per selected speaker. Default: 30 per split.
It writes local paths and original/normalized transcripts without copying audio.

All human judgment fields begin unset. A fluent reviewer listens and fills in
transcript correctness, tone correctness, recording usability, corrections, and
notes. Use an independent second review/adjudication for disputed items. This
sample is not a curated minimal-pair tone benchmark; that requires separately
checked words, meanings, orthography, and recordings. Review packs and their
speaker/transcript information stay outside Git.

## Igbo and Hausa

`prepare_igbo_hausa.slurm` applies the existing metadata adapter, split policy,
sampled header checks, and native-review sampling to the two languages. It does
not perform their full audio audits. Before mixing languages, run a new joint
speaker/prompt/audio-duplicate check across the combined manifests.

Only code and aggregate reports belong in this repository. Audit rows, SQLite
indexes, review packs, and prepared manifests stay on orange.
