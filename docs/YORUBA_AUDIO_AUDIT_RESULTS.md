# Completed Yoruba audio audit

All 16 CPU audit shards and the merge job completed successfully. Successful job
completion means the audit covered its inputs, not that every recording is usable.

| Result | Count |
| --- | ---: |
| Expected manifest rows | 500,340 |
| Decoded successfully | 500,336 |
| Read/decode errors | 4 |
| Missing audit records | 0 |
| Unexpected/mismatched audit records | 0 |
| Exact decoded duplicate groups | 2,524 |
| Duplicate rows beyond one per group | 7,350 |
| Cross-split exact duplicate groups | 0 |

## Measurements requiring review

| Flag | Files |
| --- | ---: |
| edge_low_level_over_0.5s | 80,160 |
| near_full_scale_samples_ge_0.1pct | 35,235 |
| rms_below_minus35_dbfs | 1,860 |
| entire_file_below_minus40_dbfs | 311 |
| digital_silence | 4 |

Flags can overlap and are provisional review cues. Low-level amplitude is not
VAD or SNR; RMS is not LUFS. Near-full-scale samples are not by themselves proof
of audible clipping. No threshold-based exclusions or source edits were applied.

The duplicate test compares sample rate, channels, and decoded float32 samples.
It detects identical canonical decoded signals, not perceptual/near duplicates.
No exact decoded duplicate group crosses train, validation, and test splits.
Duplicate groups within a split still require selection before training.

## Errors

- `LibsndfileError`: 4 records.

Per-file paths and error details remain in the private shard records. Investigate
the four errors and exclude or repair affected candidates before training; an
audit error is not automatically evidence that a file is corrupt.

## Native-speaker review

The Yoruba pack contains 90 speaker-diverse items. Its status is
`awaiting_native_speaker_review`; no transcript or tone judgments have been
invented. Igbo and Hausa each also have 90-item packs from metadata preparation.

- Full audit: CPU job `52479620` (16 shards, exit 0).
- Merge: CPU job `52479621` (exit 0).
- Aggregate output: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-audio-audit/2026-11-23-v1/full/merged`.
- Yoruba review pack: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-audio-audit/2026-11-23-v1/full/native-review`.

See [methodology](AUDIO_AUDIT.md) and [language preparation results](STAGE2_PROGRESS_2026-11-23.md).

## Remaining work

Review failed reads, choose a duplicate policy, inspect quality-flagged examples,
and obtain native-speaker transcript/tone judgments. Full audio decoding for
Igbo and Hausa and a cross-language leakage check are still pending. No baseline
model training has started. Audio files, transcripts, and per-record results are
not uploaded to GitHub.

Follow-up: [speaker and transcript comparison of duplicate groups](DUPLICATE_LABEL_REVIEW.md).

Selection follow-up: [versioned candidate manifests and review pack](YORUBA_CANDIDATE_RESULTS.md).
