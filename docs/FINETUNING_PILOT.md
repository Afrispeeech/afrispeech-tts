# Yoruba fine-tuning pilot and reviewer handoff

The project owner will involve a fluent Yoruba reviewer. The next candidate pilot contains **156 clips, 663.06 seconds (11.05 minutes)** from one source speaker ID: 142 adaptation-training clips (602.64 seconds) and 14 internal development clips (60.42 seconds). These are candidate selections, not certified training examples.

`scripts/build_finetune_pilot.py` verifies hashes of all three source candidate manifests. It profiles source training speakers and deterministically selects a speaker with enough material for both pilot roles. Only unflagged recordings with declared durations of 1-12 seconds are prioritized. This does not reject flagged recordings from the wider dataset. Each role has unique normalized prompts, and no normalized prompt occurs in both roles. Original text and source split=train are preserved.

The internal adaptation-development role comes from the source training split. It is not the existing speaker-disjoint validation or test benchmark. No existing evaluation recordings enter the pilot.

## Review packages

The pilot is divided into four nonoverlapping offline webpage ZIP files:

| Batch | Clips | Order |
| --- | ---: | --- |
| 01 | 30 | First pass; all 14 internal-development clips and 16 adaptation-training clips |
| 02 | 42 | Remaining adaptation-training clips |
| 03 | 42 | Remaining adaptation-training clips |
| 04 | 42 | Remaining adaptation-training clips |

Send batch 01 first. The reviewer extracts the whole ZIP, opens `listen.html` on a computer, enters a reviewer ID, and judges audio usability, transcript agreement, and written tone marks separately. They can propose corrected text and explain uncertainty in notes. They should download decisions after each session and return the batch-specific JSONL file. Sending only the HTML omits the audio; keep the extracted folder structure intact.

The webpages attempt browser-local progress saving, but the downloaded decision file is the durable record. Use the same browser and folder when continuing. Nothing is sent to an external server. Reviewers should use Unsure or leave a field unreviewed where they cannot make a judgment. A saved review is not automatically approval, and proposed corrected text does not replace source text until validated.

The earlier 90-item speaker-diverse review pack is a separate evaluation task. The immediate fine-tuning handoff is these 156 clips plus one separate quiet-reference check; the full corpus is not being sent for manual review.

## Separate quiet-reference check

`scripts/build_quiet_review.py` packages the original evaluation sample 24 and a labeled gain-only listening aid. The preview preserves duration and sample rate and does not trim, denoise, or change pitch. It is not substituted into training. The reviewer should determine whether the original recording is usable and matches the complete transcript; neither low level nor the preview establishes rejection automatically. The existing evaluation scorecard and candidate dataset remain unchanged pending a recorded decision.

## Training implementation

The dedicated [MMS/VITS fine-tuning implementation](https://github.com/ylacombe/finetune-hf-vits) is pinned as `third_party/mms-finetune` at commit `6f3f51f4d667f5c3eef89484d151ffd39d2c2b89`. Its MIT license is retained. The MMS checkpoint and source dataset retain their existing terms.

The [upstream training workflow](https://github.com/ylacombe/finetune-hf-vits#2-model-selection) requires discriminator-equipped training weights and compiled monotonic alignment code. The cached Yoruba checkpoint used for inference is not by itself the complete training initialization for this workflow. Before a training run, prepare an isolated compatible environment, obtain/convert the Yoruba discriminator, check the data adapter and tokenizer, and run a small training smoke test. Upstream example settings that publish models or overwrite outputs must not be copied blindly; our eventual run should keep uploads disabled and use a fresh private output directory.

The pilot was initially prepared without training. A later [20-step technical smoke test](MMS_SMOKE_RESULTS_2026-12-03.md) validated an isolated trainer and converted checkpoint under explicit project-owner authorization. The original pilot report still records `training_allowed=false`: linguistic approval of selected records remains pending. The smoke test does not certify tone quality or approve a production training run. Speaker IDs are source labels, not independently verified identities. Source audio and earlier manifests are preserved.

## Run and validation

```sh
python scripts/build_finetune_pilot.py --source /path/to/candidate-version \
  --output /new/path/selection --train-seconds 600 --dev-seconds 60
python scripts/export_native_review.py --sample /new/path/selection/review-sample \
  --output /new/path/review-pack --allowed-audio-root /path/to/source/audio
```

HiPerGator preparation job `52933921` completed successfully. All 21 Python tests passed on the compute node. Pilot tests verify provenance rejection, prompt separation, Unicode retention, deterministic selection, unchanged sources, and pending training status. Review audio, manifests, speaker IDs, and per-record decisions remain in private storage rather than Git.
