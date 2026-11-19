#!/bin/bash
#SBATCH --job-name=afrispeech-yoruba-data
#SBATCH --account=ufdatastudios
#SBATCH --qos=ufdatastudios
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail

: "${RUN_ROOT:?Set RUN_ROOT to a new prepared-data run directory}"
SOURCE_ROOT="${SOURCE_ROOT:-/orange/ufdatastudios/c.okocha/tonal-audio-datasets}"
REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit this job from the afrispeech-tts repository root}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$REPO_ROOT"

"$PYTHON_BIN" scripts/prepare_manifest.py \
  --metadata "$SOURCE_ROOT/extracted/yoruba/metadata.csv" \
  --audio-root "$SOURCE_ROOT/extracted/yoruba/audio" \
  --output "$RUN_ROOT/manifests" --language yoruba

"$PYTHON_BIN" scripts/validate_audio_headers.py \
  --manifest-dir "$RUN_ROOT/manifests" \
  --output "$RUN_ROOT/audio-header-sample.json" --per-split 30

echo "STAGE_1_AND_HEADER_SAMPLE_COMPLETE"
