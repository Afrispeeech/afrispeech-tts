# Yoruba native review and MMS reference baseline

## Completed on 2026-11-24

- Built a fresh 90-item review sample from candidate version `2026-11-24-user-review-v1`: 30 distinct speaker IDs per split, one recording per selected speaker. Seed: `20261124`. HiPerGator job `52609229` completed successfully.
- Exported original audio copies and a Unicode-safe offline review form. All 90 downloaded copies were checked against their recorded source SHA-256 values. This is a speaker-diverse diagnostic sample, not a corpus-wide quality estimate or a curated minimal-pair benchmark.
- Synthesized three test-split prompts using the unchanged, cached MMS Yoruba checkpoint at revision `d359e06b481cb5402e2e4215475b90c07a3f12e2`. HiPerGator CPU job `52609597` completed successfully. No training or adaptation occurred.
- Saved the outputs at the checkpoint's configured **16,000 Hz**. Source recordings remain at their original rate; no blanket resampling, trimming, or loudness normalization was applied.
- All generated waveforms were nonempty, finite, and nonzero. The three inputs produced no unknown-token IDs. Orthographic probes `owó`, `òwò`, and `owò` produced distinct token sequences. This checks only tokenization, not pronunciation, semantic validity, or tone accuracy.

The CPU inference run used two threads with torch `2.13.0+cu130`, transformers `4.47.1`, numpy `2.2.6`, and soundfile `0.14.0` in the existing research environment. Generated durations were 3.952, 2.032, and 1.936 seconds. These three clips are a functional smoke test, not a hardware benchmark or evaluation result.

## Review workflow

Open the new native-review `listen.html` beside its `audio/` directory. Enter a reviewer ID. For each clip, judge audio usability, transcript agreement, and correctness of written tone marks separately. Choose **Unsure** where appropriate. Audio-only reviewers should leave the linguistic fields unset.

Use **Download review decisions** before closing. The exported JSONL is the durable record; browser storage is only a convenience. The download preserves IDs, original text, source-audio hashes, reviewer identity, timestamps, and unset judgments. Optional corrected transcripts do not automatically replace source text.

Use the separate MMS comparison page to hear each original recording beside its synthesized counterpart. The checkpoint is single-speaker and does not clone the reference speaker, so this comparison targets words, pronunciation, tone, and naturalness rather than voice matching. Both references and synthesis still need linguistic review.

Completed review decisions must be validated against their original sample before use. A `review_recorded` status alone is not approval: false and unsure answers are valid review outcomes. No review decisions have been fabricated or inferred from playback.

## Reproduce

```sh
python scripts/build_native_review.py --manifest-dir /path/to/candidates/manifests \
  --output /new/path/sample --per-split 30 --seed 20261124
python scripts/export_native_review.py --sample /new/path/sample \
  --output /new/path/listening-pack --allowed-audio-root /path/to/source/audio

# Use an environment with the model dependencies; compute node required.
python scripts/run_mms_baseline.py --checkpoint /path/to/cached/mms-tts-yor \
  --items /new/path/sample/items.jsonl --output /new/path/baseline --limit 3
python scripts/export_mms_comparison.py --baseline /new/path/baseline \
  --review-pack /new/path/listening-pack --output /new/path/comparison
```

The review and baseline outputs live in private orange storage under `afrispeech-prepared/tts/yoruba-native-review/2026-11-24-v1` and `afrispeech-prepared/tts/mms-yor-baseline/2026-11-24-v1`. Audio, per-record transcripts, manifests, and review decisions stay outside Git.

## Before fine-tuning

1. Have a fluent Yoruba reviewer complete the transcript/tone sample and listen to the reference baseline. Track disagreements and uncertain tone markings rather than inventing labels.
2. Review a larger targeted quiet-audio batch, using the previous 13 rejections to prioritize inspection rather than applying a blanket loudness threshold. Reconcile any new exclusions in a fresh candidate version.
3. Select a reviewed training pilot with enough examples per chosen speaker. Choose the fine-tuning implementation explicitly: the current sparse Transformers VITS submodule is an inference implementation, not a complete MMS trainer. Verify checkpoint, tokenizer, speaker conditioning, and model-specific preprocessing compatibility before training.
4. Keep held-out speaker and prompt separation intact. Validate a small training/inference smoke run before scheduling a longer GPU job. The planned tone-conditioned VITS track remains future work.

The original planning PDF's proposed 22,050 Hz preprocessing is not applied to MMS indiscriminately: this cached checkpoint expects 16 kHz. Its proposed raw-F0 tone thresholds, quality thresholds, timelines, and model-size estimates are not established results of this project.

## Validation

All 15 Python data-preparation tests pass locally and on HiPerGator. The exported page's actual JavaScript was exercised with Node: downloaded decisions preserve Unicode, explicit false/unsure answers, and unreviewed rows, with browser storage both enabled and unavailable. A reviewer ID is required before export. Source copying also rejects paths outside the allowed audio root and escapes transcript HTML/script content.
