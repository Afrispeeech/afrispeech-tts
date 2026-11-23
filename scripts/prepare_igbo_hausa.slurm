#!/bin/bash
#SBATCH --job-name=afrispeech-language-data
#SBATCH --account=ufdatastudios
#SBATCH --qos=ufdatastudios
#SBATCH --partition=hpg-default
#SBATCH --array=0-1%2
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
: "${PREP_ROOT:?Set PREP_ROOT to a new run directory}"
SOURCE_ROOT="${SOURCE_ROOT:-/orange/ufdatastudios/c.okocha/tonal-audio-datasets}"
cd "${SLURM_SUBMIT_DIR:?Submit from afrispeech-tts}"
LANGUAGES=(igbo hausa)
LANGUAGE="${LANGUAGES[$SLURM_ARRAY_TASK_ID]}"
RUN_ROOT="$PREP_ROOT/$LANGUAGE"
python3 scripts/prepare_manifest.py \
  --metadata "$SOURCE_ROOT/extracted/$LANGUAGE/metadata.csv" \
  --audio-root "$SOURCE_ROOT/extracted/$LANGUAGE/audio" \
  --output "$RUN_ROOT/manifests" --language "$LANGUAGE"
python3 scripts/validate_audio_headers.py \
  --manifest-dir "$RUN_ROOT/manifests" --output "$RUN_ROOT/audio-header-sample.json" --per-split 30
python3 scripts/build_native_review.py \
  --manifest-dir "$RUN_ROOT/manifests" --output "$RUN_ROOT/native-review" --per-split 30
