# Experimental Yoruba Pocket TTS adaptation

## Order of work

1. Run the original English Pocket teacher on an English control and frozen Yoruba prompts. This is an inference baseline, not evidence that the original model supports Yoruba.
2. Fit a Yoruba tokenizer using training text only, retain tone marks and underdots, obtain real word alignments, and verify a short supervised calibration with checkpoint reload.
3. Run a bounded supervised Yoruba pilot on aligned training data and a separate validation split. Compare frozen prompts and held-out metrics before extending training.
4. Consider Gaussian Z RL only after supervised adaptation and independent validation of the reward on Yoruba. Keep reward-development prompts separate from the final test set.

Upstream's English ASR reward must not be used unchanged for Yoruba. Lower ASR word error does not establish lexical-tone or natural-intonation accuracy. No fluent Yoruba review has been completed; current training is explicitly exploratory research.

## Reproducible setup

The source is pinned at Pocket commit `a228e828a41fc919ebc7db15fbb367ea7fc3c35e`. The dedicated `.venv-pocket-train` uses Python 3.10.8, CUDA PyTorch 2.5.1, and NumPy 2.2.6. It is separate from the MMS environment. See `requirements-pocket-training.txt`; install the matching CUDA torch/torchaudio wheels separately, then install the pinned Pocket source with `--no-deps -e third_party/pocket-tts`.

The official English 24-layer checkpoint is pinned at Hugging Face revision `492522650173a0653b7575cdc25ae09810e5d741`; its original tokenizer is pinned at revision `00eac05ed3d16bdc3f6b5d598874019c34a89214` of `kyutai/pocket-tts-without-voice-cloning`. Asset paths, hashes, environment freeze, and local run configurations are retained on HiPerGator, outside Git. Authenticate privately if access is required; never put credentials in repository files.

## Data and tokenizer

The November 24 reviewed candidate supplies 490,017 training, 1,332 validation, and 1,621 test records. `prepare_pocket_data.py` verifies source hashes and chooses a deterministic, unflagged 2.4–12-second training subset: 91,169 recordings totaling 100.0001 declared hours, with 1,540 speaker IDs. The initial validation subset has 200 recordings and 74 speaker IDs. These are selection counts before alignment quarantine.

The 4,000-token tokenizer is trained on all 490,017 training transcripts, never on validation or test text. Every training transcript round-trips exactly with zero unknown tokens. Tone marks and underdots remain distinct; text is not rewritten from ASR predictions. Separate lineage files retain original IDs and raw text because Pocket's training manifest accepts only its own schema.

`align_pocket_yoruba.py` uses the official Pocket aligner with the explicit Yoruba adapter of `facebook/mms-1b-all`, pinned at revision `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd`. It verifies adapter/head weights and Yoruba vocabulary, applies per-recording feature-extractor normalization, and validates word coverage, timing bounds, and actual Pocket prompt/target cuts. It quarantines unusable rows rather than fabricating timings. Forced alignment measures timing against the supplied transcript; it does not certify transcript or tone correctness.

Source recordings stay unchanged. Analysis resampling and model encoding happen in memory. Audio, weights, per-recording manifests, transcript corpora, and generated samples stay outside Git. NaijaVoices declares CC BY-NC-SA 4.0; upstream code and model terms continue to apply. No commercial-use or release clearance is inferred from a successful run.

## Supervised checks and pilot

All 109 upstream training tests passed in the dedicated environment. Calibration alignment accepted 126/128 training clips and 32/32 validation clips. Two clips lacked a safe prompt/target cut and were quarantined.

The original teacher generated finite, nonzero waveforms for the English control and three frozen Yoruba prompts. Those outputs establish that inference runs, not Yoruba intelligibility.

The 50-step supervised calibration completed on December 6, 2026 (job `54432373`), with finite gradients and losses, periodic checkpoints, optimizer state, and an exported inference model. Its final validation loss was 0.66164 on two mini-batches; this small technical check is not a quality benchmark. `verify_pocket_calibration.py` checks saved tensors and reloads the inference export before allowing the larger pilot.

The pilot starts fresh from pretrained audio weights with reset text embeddings and the validated Yoruba tokenizer. Settings: 1,000 optimizer steps, batch 8 with accumulation 8 (effective batch 64), AdamW at 2e-4 with 100 warmup steps, gradient clipping at 1.0, EMA 0.999, validation and checkpointing every 100 steps. RL and REFL are disabled. No claim of convergence is made from this bounded pilot.

`configure_pocket_training.py` requires complete accepted-plus-quarantined coverage of all selected inputs, frozen alignment hashes, separate train/validation prompts, and a successful calibration reload. `run_pocket_supervised.py` verifies frozen configuration, manifests, and tokenizer before starting upstream training. `start_pocket_pilot.py` combines those stages and is intended to run only after successful alignment and verification dependencies. Failed prerequisites must prevent training.

## Evaluation after training

Use frozen unseen prompts to compare the unadapted baseline and pilot under the same voice prompt and synthesis settings. Report held-out loss, ASR WER/CER with stated Yoruba calibration limitations, speaker similarity when applicable, duration and failure rate, and measured latency/real-time factor. Pitch contour and voiced/unvoiced measurements require comparable aligned references; they do not independently certify lexical tones. Obtain fluent-speaker judgments of intelligibility, tone, pronunciation, and intonation before describing the checkpoint as linguistically validated or releasing it.

## December 6 launch status

Calibration checkpoint verification completed successfully (job `54433027`): finite model/EMA/optimizer tensors and successful inference-export reload. Full alignment is running as array `54433376` over four shards with at most two concurrent L4 GPUs. The initial shard has written 256 aligned records with no upstream skips; final quarantine counts are not yet available. Supervised pilot job `54433377` is queued with successful-alignment and successful-verification dependencies; it has not begun optimizer steps at this status snapshot. Slurm will launch it automatically if those prerequisites pass. Earlier alignment attempts were cancelled to remove slow per-recording shared-filesystem metadata scans.

## Completed pilot and listening export

Job `54433377` completed all 1,000 steps with exit code 0 in 1h 29m 48s. Final aligned data: 90,393 training recordings (99.4524 hours) and 200 validation recordings. Training/validation metrics and gradients were finite. Validation loss fell from 0.50854 at step 100 to 0.38336 at step 1,000; this is not a linguistic quality score. The final checkpoint and EMA tensors passed finite checks, and the inference export reloaded successfully.

Listening export job `54472673` generated four matched examples using the existing English control and three frozen held-out Yoruba prompts, the original reviewed voice recording, seed 20261206, and CPU inference. All four outputs are finite and nonzero; none hit the 15-second cap. The private listening app includes original-model outputs, pilot outputs, and three matching human references. Audio and transcript-level review artifacts stay outside this public repository. Fluent-speaker review remains pending; RL is disabled.
