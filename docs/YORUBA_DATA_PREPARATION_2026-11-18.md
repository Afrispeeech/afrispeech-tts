# Yoruba data preparation: 2026-11-18

Status: metadata preparation and a sampled FLAC-header check completed.
These outputs are candidates for further audio and linguistic validation, not
certified training-ready speech.

Source: extracted NaijaVoices Yoruba metadata (622,156 rows).

| Split | Utterances | Metadata hours | Speakers |
| --- | ---: | ---: | ---: |
| train | 497,368 | 497.69 | 1,583 |
| validation | 1,348 | 1.47 | 90 |
| test | 1,624 | 1.55 | 89 |

The splits are speaker-disjoint and case-folded/NFC-normalized-prompt-disjoint.
Independent speaker and prompt buckets reserve evaluation material; only rows
whose assignments match are retained. Utterance ratios therefore are not 90/5/5.

## Excluded from these manifests

| Reason | Rows |
| --- | ---: |
| duration_out_of_range | 10,510 |
| text_control_character | 82 |
| invalid_duration | 4 |
| speaker_prompt_partition_mismatch | 111,220 |

Partition mismatches are allocation exclusions, not a judgment that those
recordings are bad. No source recordings or metadata were deleted.
Raw transcripts are preserved beside normalized transcripts in accepted rows;
90,453 metadata-eligible texts required NFC or whitespace normalization before
partition selection. Tone labels remain unverified.

## Sampled audio checks

Thirty files were selected by seeded reservoir sampling from each split.
All 90 sampled FLAC headers were readable, mono, 48 kHz, and within 0.1 seconds
of their declared metadata durations. These are header checks only; full audio
decoding, clipping/SNR/loudness assessment, duplicate-audio detection, transcript
alignment, and native-speaker tone review remain outstanding.

## Reproduce and locate

- CPU SLURM job: `51942967` (completed, exit 0).
- Run directory: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/naijavoices-yoruba/2026-11-18-v2`.
- Source metadata SHA-256: `bd9c745716b4a59c9ed5e8fc8fd4c0c741ce3f984da77a89d892dd020a226dd5`.
- Manifest-builder SHA-256: `14227cbee412a6a7c55038fec9f214652ef7f45935069102f015a5f6e44d3f57`.
- Seed: `afrispeech-v1`; duration range: 0.5-15 seconds.
- Four unit tests passed locally and on HiPerGator.
- See [preparation instructions](DATA_PREPARATION.md) for commands and limitations.

Manifests, source transcripts, per-file reports, and recordings remain on
HiPerGator outside Git. Only code, configuration, and aggregate results are published.
