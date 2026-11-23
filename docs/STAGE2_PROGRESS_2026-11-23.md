# Data preparation progress: 2026-11-23

The stage-two tools passed seven tests locally and on HiPerGator. No model
training has started, and no original recordings were changed or deleted.

## Completed pilot

The Yorùbá pilot read 1,000 complete candidate recordings: all decoded, with
48 kHz audio. This is a prefix pilot for implementation/runtime checking, not a
random corpus-quality estimate. Provisional review flags were:

| Flag | Files |
| --- | ---: |
| edge_low_level_over_0.5s | 171 |
| near_full_scale_samples_ge_0.1pct | 65 |
| rms_below_minus35_dbfs | 7 |

Flags may overlap. They are review cues rather than automatic rejection rules.

## Igbo and Hausa metadata

| Language | Split | Utterances | Metadata hours | Speakers |
| --- | --- | ---: | ---: | ---: |
| igbo | train | 483,740 | 522.05 | 1627 |
| igbo | validation | 946 | 1.01 | 79 |
| igbo | test | 1,543 | 1.67 | 102 |
| hausa | train | 578,572 | 504.11 | 1700 |
| hausa | validation | 2,171 | 1.86 | 91 |
| hausa | test | 1,064 | 0.93 | 88 |

Each language has speaker- and normalized-prompt-disjoint metadata splits,
90 sampled headers that passed, and a 90-item speaker-diverse native-review
pack. Duration totals are metadata-based. These languages have not undergone
full decoding or native review yet. Check joint leakage again before mixing
languages.

## Full Yoruba audit

The full audit was submitted as CPU array job `52479620` for
all 500,340 accepted manifest rows. It uses 16 shards with at most four two-CPU
tasks running concurrently. Merge/review-pack job `52479621` depends on
all shards completing successfully. Full-corpus results are pending at the time
of this update; submission is not completion.

- Pilot output: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-audio-audit/2026-11-23-v1/pilot`.
- Full audit shard output: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-audio-audit/2026-11-23-v1/full`.
- Language manifests/review packs: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/naijavoices-extra/2026-11-23-v1`.

Review packs contain local paths and transcripts, and all linguistic judgments
remain unset. A native reviewer must listen before assigning transcript/tone
labels; the code does not certify tone correctness. See [audit methodology](AUDIO_AUDIT.md).

Only code and aggregate reports are published. Per-record audits, transcripts,
recordings, environments, and SQLite indexes remain on HiPerGator outside Git.

## Full audit completion

The audit and merge have now completed. See the
[completed Yoruba audit results](YORUBA_AUDIO_AUDIT_RESULTS.md) for coverage,
read/decode failures, duplicate findings, and review flags.
