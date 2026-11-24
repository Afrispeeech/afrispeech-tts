# Yoruba candidate dataset results

A new versioned candidate dataset was built from 500,340 audited rows. No source
audio, original manifests, or speaker/transcript labels were edited or deleted.
These candidates are not certified training-ready: listening and linguistic
review remain pending.

## Retained candidates

| Split | Recordings | Declared hours | Speakers |
| --- | ---: | ---: | ---: |
| train | 490,030 | 491.17 | 1583 |
| validation | 1,332 | 1.42 | 90 |
| test | 1,621 | 1.55 | 89 |

Total retained: **492,983 recordings**.

## Exclusions from this new version

| Reason | Recordings |
| --- | ---: |
| label_consistent_exact_duplicate | 7,349 |
| confirmed_read_decode_failure | 4 |
| digital_silence | 4 |

The four original read/decode failures were retried and all failed again with
libsndfile errors. Their files exist and contain FLAC headers; diagnostics
include lost synchronization and decoder errors. An independent decoder was
not available in this environment. These files were quarantined from the
candidate manifest, not repaired or deleted.

The four digitally silent files contain only zero-valued decoded samples.
The duplicate rule removes repeat rows only from groups with consistent speaker
and transcript labels. One deterministic representative remains for each such
group. Every exclusion is recorded in a reversible ID/reason ledger.

## Quality review

No new clipping, low-volume, or pause thresholds were used for automatic
exclusion. The following flags remain on retained candidates and may overlap:

| Review flag | Recordings |
| --- | ---: |
| edge_low_level_over_0.5s | 79,937 |
| near_full_scale_samples_ge_0.1pct | 34,946 |
| rms_below_minus35_dbfs | 1,860 |
| entire_file_below_minus40_dbfs | 311 |

The listening pack contains **39 distinct recordings**, sampled
across these flags and unflagged controls. It preserves the original audio
levels and includes a static local audio player and an editable review template.
All listening judgments are initially unset. The player does not save answers;
record decisions in the review template or return a review list.

- Candidate run: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-candidates/2026-11-23-v1`.
- Manifests: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-candidates/2026-11-23-v1/manifests`.
- Exclusion ledger: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-candidates/2026-11-23-v1/excluded.jsonl`.
- Read/decode diagnostics: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-candidates/2026-11-23-v1/failed_file_investigation.json`.
- Listening player: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-candidates/2026-11-23-v1/quality-review/listen.html`.
- Portable private listening pack: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-candidates/2026-11-23-v1/quality-review.zip`.
- CPU job: `52533877` (completed, exit 0; 12 minutes 24 seconds).

Eleven tests passed locally and on HiPerGator, including preservation of source
files/manifests, deterministic one-copy retention, error/silence exclusion, and
retention of quiet but nonzero audio for review. Source hashes, audit coverage,
duplicate membership, and final row accounting were checked.

See [selection methodology](CANDIDATE_DATASET.md). Per-record results and audio
remain outside Git. No baseline model training has started.
