#!/bin/bash
#SBATCH --job-name=afrispeech-audio-audit
#SBATCH --account=ufdatastudios
#SBATCH --qos=ufdatastudios
#SBATCH --partition=hpg-default
#SBATCH --array=0-15%4
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
set -euo pipefail
: "${MANIFEST_DIR:?Set MANIFEST_DIR}"
: "${AUDIT_ROOT:?Set AUDIT_ROOT}"
: "${SOURCE_AUDIO_ROOT:?Set SOURCE_AUDIO_ROOT}"
: "${AUDIT_PYTHON:?Set AUDIT_PYTHON to the dedicated audit environment}"
cd "${SLURM_SUBMIT_DIR:?Submit from afrispeech-tts}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHARD="$(printf 'shard-%03d' "${SLURM_ARRAY_TASK_ID}")"
"$AUDIT_PYTHON" scripts/audit_audio.py \
  --manifest-dir "$MANIFEST_DIR" --allowed-audio-root "$SOURCE_AUDIO_ROOT" \
  --output "$AUDIT_ROOT/$SHARD" --num-shards 16 \
  --shard-index "$SLURM_ARRAY_TASK_ID" --workers 2
