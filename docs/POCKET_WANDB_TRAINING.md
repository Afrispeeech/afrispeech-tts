# Pocket continuation to 10,000 steps with Weights & Biases

The owner reports that step 5,000 is better than step 1,000 but remains inadequate, particularly the short output for the 17-word development sentence. This is owner feedback, not a submitted six-prompt scorecard or verified lexical-tone annotation. The authorized next experiment continues the existing supervised model and optimizer from step 5,000 to 10,000 total steps.

## Training and resume checks

`continue_pocket_with_wandb.py` preserves the original run and creates an isolated `continuation-10000` directory on orange. It verifies frozen configuration, data manifests, tokenizer, checkpoint hash, and optimizer presence before preparing the new run. Upstream setup must restore both the model and optimizer at exactly step 5,000 before any update is allowed. Training retains batch 8, accumulation 8, learning rate 2e-4, EMA 0.999, and the existing data. Validation and checkpoints occur every 500 steps. RL remains disabled.

The original checkpoint and optimizer are linked into the new output directory; upstream writes later checkpoints under new names, preserving the original files. Training runs in a child process so upstream's immediate process exit cannot bypass W&B finalization in its separate logging process.

## Isolated W&B setup

W&B 0.31.3 is installed in `.venv-pocket-logging`, separate from the unchanged Pocket CUDA environment. See `requirements-pocket-logging.txt`. The project is `afrispeech-tts`. Authentication comes only from existing environment/private login configuration. No credential belongs in source, Slurm arguments, manifests, or documentation. The key shared in chat was not copied into this implementation.

At submission, both saved credential sources failed authentication. Logging is therefore configured offline; training can proceed while private authentication is renewed. Offline W&B run records can be synchronized later with the logging environment's `wandb sync` command after successful login. Remove a stale `WANDB_API_KEY` environment override when using a replacement private netrc login. No cloud dashboard URL is claimed until online initialization or synchronization succeeds.

## What is recorded

`pocket_wandb_logger.py` tails the real `progress.jsonl` files using complete newline-terminated records. It backfills the earlier 1,000- and 5,000-step histories, then tracks the current continuation. Duplicate checkpoint events at the same step are suppressed. Charts use the actual optimizer step as `global_step`, independently of W&B's internal record counter.

The explicit scalar allowlist includes flow loss, EOS loss, total loss, flow diagnostics, validation objectives, learning rate, gradient norm, throughput, process memory, and saved checkpoint steps. W&B's normal runtime metadata and system monitoring remain available in its process. Code/git capture and console capture are disabled. The adapter does not upload recordings, transcripts, full training configurations, or model artifacts; record-level paths and run-start configuration paths are filtered out of scalar events.

For the 17-word development prompt, historical raw/EMA durations and their ratios to the reference duration are recorded. These are duration diagnostics, not deletion rates, intelligibility scores, or tone scores. The shorter raw output at step 5,000 must not be presented as improved coverage. The same prompt, voice recording, seed, and synthesis settings remain the comparison controls.

## Verification and operation

All eight existing preparation/resume tests and three new logger tests passed. New tests cover scalar privacy filtering, nonfinite rejection, distinct validation metrics, partial Unicode writes, and avoiding event replay. A real offline SDK integration check logged an existing validation event and finalized successfully; it performed no training.

`wandb-status.json` records actual mode, run ID, URL when online, latest logged step, and backfilled event count. `_RESUME_VERIFIED` records the restored model/optimizer steps. If logging fails after training starts, the full local JSONL records remain available and `tracking-warning.json` exposes the problem. Training termination is communicated to the logger explicitly so it can flush and finalize. A logging failure must not silently erase training history.

## Verified launch

Job `54527553` is running. Exact model and optimizer resume at step 5,000 passed. The first observed updates beyond step 5,000 had finite losses and gradients. W&B run ID `e77b06cdbd8b` initialized in offline mode and backfilled the earlier scalar histories; no cloud URL exists until authentication is renewed and synchronization succeeds. The 17-word prompt duration ratios remain diagnostic measurements, not quality scores.

## Verified live cloud tracking

The user explicitly authorized the supplied key. Login through the SDK hidden prompt succeeded; the credential is managed by the private W&B login configuration and is absent from source and command arguments. A separate CPU logging bridge follows the running GPU job with the same W&B run ID, backfills earlier history, and records new events online. Cloud API verification found training metrics through step 5,160. The dashboard URL is retained in private runtime state.

The bridge writes `wandb-cloud-status.json` separately from the existing offline logger status. Its own CPU-node system statistics are disabled so that they are not presented as training hardware metrics; actual training loss, throughput, and process memory come from trainer JSONL events. The offline logger remains a backup. Both loggers finalize from the training process exit record. The training job was not restarted.
