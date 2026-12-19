# Separate Igbo and Hausa Pocket pilots

The current experiment trains independent Igbo and Hausa models before attempting a shared model. Yoruba checkpoints remain separate. Both new languages initialize from the original pretrained Pocket weights, reset the text embedding for a new 4,000-piece tokenizer, and start a fresh optimizer. They do not resume the Yoruba optimizer or reuse its token IDs.

## Data and alignment

The frozen, audited selections contain 90,109 Igbo and 98,089 Hausa training recordings (approximately 100 declared hours per language), plus 200 validation recordings each. Speaker/prompt split checks, exact-audio duplicate handling, and corrupt/silent-file exclusions precede selection. Sources are preserved. Native transcription, pronunciation and tone approval remains pending; these are research candidates.

Full alignment job `55978985` runs four training shards and one validation task per language, with at most four concurrent L4 GPUs. The language-specific pinned MMS adapter is used only for word alignment. Alignment language, artifact hashes, transcript identity, word timing, prompt/target cuts, coverage and row accounting are checked. Failed rows are quarantined, never given fabricated timestamps. All shards must complete before a 1,000-step pilot starts.

`train_pocket_language_tokenizer.py` fits training text only. It checks exact character round trips, unknown-token counts, 4,000-piece vocabulary size and orthographic contrasts, including Igbo tone marks and Hausa hooked letters. Validation text is checked after fitting; final-test text is not used.

The Igbo audit found 57 alternative segmentations among 477,621 training-text rows, with zero text round-trip failures. SentencePiece and the JSON implementation can order pieces differently for repeated punctuation or repeated syllables. A difference is accepted only if the differing spans contain exactly the same multiset of piece IDs, their literal piece concatenations are identical, and both decoders reconstruct the original text. Other differences fail. The frozen JSON tokenizer is used consistently by training and inference; reports explicitly distinguish exact token-ID agreement from these equal-score, lossless ties. No text or tone marks are rewritten to make conversion pass. Hausa's original full-corpus check passed with exact ID agreement.

## Training gates

`train_separate_pocket_language.py` first derives split-preserving calibration inputs from the actual completed MMS calibration outputs, copying timestamps without alteration. A 50-step supervised run must have finite train/validation metrics, finite raw/EMA/optimizer tensors, and a successfully reloaded exported inference model. This checks the training pipeline, not linguistic quality.

Each 1,000-step pilot then starts again from the pinned pretrained teacher with its own tokenizer and fresh embeddings/optimizer, using the complete accepted training alignment selection. The pilot is not a continuation of the 50-step dry run. Pilot settings match the established Yoruba supervised setup: batch 8, accumulation 8, learning rate 2e-4 with 100 warmup steps, EMA 0.999, validation/checkpoints every 100 steps, and no reinforcement learning. The final checkpoint also receives finite-state and inference-reload verification.

Training uses `run_pocket_supervised.py` for configuration, manifest and tokenizer hash checks and the 1,000-step bound. `verify_pocket_calibration.py` retains its original 50-step default and now accepts a stage/expected step for the final pilot verification. W&B runs are isolated by language and phase; only scalar objectives and aggregate configuration are logged. Audio, transcripts, source code and model weights are not uploaded to W&B. Local JSONL records remain available if online tracking is unavailable.

## Submitted jobs

| Stage | Igbo | Hausa |
| --- | --- | --- |
| Full alignment | `55978985`, tasks 0–4 | `55978985`, tasks 5–9 |
| Tokenizer | `55980387` (verified retry) | `55979204_1` |
| 50-step training/reload check | `55980433` | `55979984` |
| 1,000-step pilot | `55980434` | `55979985` |

Initial token-conversion attempts and their canceled dependent jobs remain in the private experiment history. Pilots have independent dependencies, so a tokenizer problem in one language does not block the other's calibration. Full alignment is a shared array dependency; a failed shard prevents pilot launch until repaired.

Artifacts live outside Git under `language-training/2026-12-19-v1/{igbo,hausa}` within the prepared TTS storage. That stage's `state.json`, Slurm logs, per-language plans and W&B status files are the live status record. Submitted jobs are not a claim that training has completed.

Next evaluation should use frozen validation prompts, matched voices/seeds, and both RAW and EMA checkpoints. Check spoken word coverage and complete endings before judging pacing, pronunciation and tone. A 1,000-step pilot is an initial checkpoint, not a final quality target or released model.
