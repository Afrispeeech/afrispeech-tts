# Isolated MMS Yoruba training setup

The project owner authorized environment setup and a short technical training smoke test while fluent Yoruba review is unavailable. This does not approve the pilot's linguistic labels, establish tone improvement, or authorize a production training run. The original pilot approval flags remain unchanged.

## Environment

Use a separate Python 3.10/3.11 environment. The HiPerGator setup uses Python 3.10.8 in `.venv-mms-train`, with torch 2.5.1+cu124 and the dependencies in `requirements-mms-training.txt`. Existing inference and audit environments are preserved. A complete `pip freeze` and `pip check` result are retained with the private run.

```sh
python3.10 -m venv .venv-mms-train
.venv-mms-train/bin/python -m pip install torch==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu124
.venv-mms-train/bin/python -m pip install -r requirements-mms-training.txt
.venv-mms-train/bin/python -m pip check
```

The pinned upstream trainer is copied to a separate build directory before compiling its Cython monotonic alignment extension. The Git submodule itself is not modified by compilation. The runtime preparation checks the trainer commit and exercises the compiled path function.

## Training checkpoint

The initialization combines the existing cached MMS Yoruba generator (revision `d359e06b481cb5402e2e4215475b90c07a3f12e2`) with the official `facebook/mms-tts` discriminator `full_models/yor/D_100000.pth`, pinned at repository revision `44cc7fb408064ef9ea6e7c59130d88cac1274671`.

The discriminator is 561,079,264 bytes. Its SHA-256, checked against its Hugging Face LFS ETag, is `83968d8f97a16940ded68694ca69480bd30e787b9e5fd2d53f81889af1ddf054`.

`scripts/prepare_mms_runtime.py` invokes the upstream converter with explicit local generator and discriminator paths. It requires the converted training model to reload without missing/unexpected keys and checks every original generator parameter for exact equality after conversion. Source generator bytes are hashed before and after preparation.

## Dataset adapter

`scripts/prepare_mms_training_data.py` requires the explicit `--technical-smoke-only` flag. It binds pilot rows back to the source candidate training manifest, checks prompt/role/speaker boundaries, and preserves raw and normalized transcripts without corrections. The input pilot remains 142 adaptation-training and 14 internal-development recordings; both originated from the source train split. The speaker-disjoint evaluation benchmark is untouched.

The adapter writes separate 16 kHz float WAV derivatives and a local Hugging Face DatasetDict. Audio processing is polyphase resampling only: no trimming, denoising, loudness normalization, or tone edits. File hashes and source/derived frame counts are retained privately. Original 48 kHz recordings remain intact.

## Technical smoke run

`configs/mms-smoke.example.json` is a template: replace private path placeholders before running. `scripts/run_local_mms_training.py` adapts only the upstream dataset-loading function to use the saved local DatasetDict, leaving upstream source unchanged.

The wrapper limits the test to at most **20 steps and 16 training clips**, with two internal-development clips in the example. It requires a fresh output directory, disables hub uploads and external trackers, and stops on nonfinite scalar training metrics. It also disables optional Hub telemetry and uses offline local checkpoints/data during training.

The smoke configuration uses a constant learning rate of `2e-5`. The first launch exposed an upstream zero-warmup/linear-scheduler incompatibility and stopped before training. A fresh output directory and constant scheduler resolved that launch issue without changing upstream source.

```sh
.venv-mms-train/bin/python scripts/run_local_mms_training.py \
  --trainer /path/to/separate/pinned/trainer/build \
  --config /private/run/smoke-config.json
```

`scripts/verify_mms_smoke.py` checks saved weights and logged metrics for finite values, confirms the final training-state checkpoint exists, reloads the final training and inference models, checks that generator parameters actually changed, and synthesizes private before/after samples with the same seed and prompt. It does not establish optimizer-resume correctness or perceptual/linguistic improvement.

All training weights, optimizer states, audio, transcripts, dataset exports, logs, and machine-specific configs stay outside Git. Code, tests, generic templates, and aggregate results can be committed. The next longer run still requires a reviewed pilot or a separately documented research protocol with explicit limitations.

Implementation references: [pinned MMS/VITS trainer](https://github.com/ylacombe/finetune-hf-vits/tree/6f3f51f4d667f5c3eef89484d151ffd39d2c2b89), [upstream conversion entry point](https://github.com/ylacombe/finetune-hf-vits/blob/6f3f51f4d667f5c3eef89484d151ffd39d2c2b89/convert_original_discriminator_checkpoint.py).
