#!/bin/bash
#SBATCH --job-name=afrispeech-audit-summary
#SBATCH --account=ufdatastudios
#SBATCH --qos=ufdatastudios
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail
: "${MANIFEST_DIR:?Set MANIFEST_DIR}"
: "${AUDIT_ROOT:?Set AUDIT_ROOT}"
: "${AUDIT_PYTHON:?Set AUDIT_PYTHON}"
cd "${SLURM_SUBMIT_DIR:?Submit from afrispeech-tts}"
"$AUDIT_PYTHON" scripts/merge_audio_audit.py \
  --manifest-dir "$MANIFEST_DIR" --shard-root "$AUDIT_ROOT" --output "$AUDIT_ROOT/merged"
"$AUDIT_PYTHON" scripts/build_native_review.py \
  --manifest-dir "$MANIFEST_DIR" --output "$AUDIT_ROOT/native-review" --per-split 30
