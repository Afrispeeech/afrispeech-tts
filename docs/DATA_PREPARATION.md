# Data preparation, stage 1

The first source adapter handles extracted NaijaVoices Yoruba, Igbo, and Hausa.
Begin with Yoruba. `configs/data_sources.json` documents the source schema;
machine-specific paths are command-line inputs, not hard-coded in the tools.

## Outputs

- `train.jsonl`, `validation.jsonl`, `test.jsonl`: model-independent manifests.
- `rejected.jsonl`: source row/ID and rejection reason, retaining traceability.
- `characters.json`: normalized character counts; this is not a model tokenizer.
- `report.json`: source metadata SHA-256, row accounting, split statistics, and limits.
- `_SUCCESS`: metadata stage finished; it does not certify audio or training readiness.

Every accepted row retains raw text, NFC-normalized text, source ID, speaker ID,
metadata duration, absolute source audio path, and pending validation flags.
No audio or original metadata is modified. Output directories must be new;
existing runs are never overwritten.

## Normalization and selection

Normalize Unicode to NFC and collapse whitespace. Preserve accents, vowel
underdots, tone marks, punctuation, and case. Reject hidden format/control
characters, missing required fields, unsafe filenames, duplicate filenames,
invalid durations, and durations outside explicit limits (default 0.5-15 seconds).
Tone annotation remains unverified; absence of a diacritic is not automatically
converted to a lexical mid-tone label.

Assign speakers deterministically using a source-prefixed ID and seed with
approximately 90/5/5 train/validation/test buckets. Independently assign normalized,
case-folded prompts to 90/5/5 buckets with a separate hash namespace. Keep rows
only when speaker and prompt assignments match. This reserves evaluation prompts
rather than letting shared training scripts crowd out nearly all held-out speakers.
Repeated prompts within one split remain allowed. Actual utterance proportions
are not 90/5/5 (under independence, roughly 81/0.25/0.25 percent of input survives).
Report every discarded row and warn if an evaluation split has fewer than 20 speakers.

This does not identify duplicate audio contents, duplicate real speakers under
different IDs, paraphrases, or every form of text equivalence. Per-language runs
must not be combined without a fresh cross-language leakage audit.

## Run metadata preparation

From the repository root, with Python 3.9 or newer:

```bash
SOURCE_ROOT=/orange/ufdatastudios/c.okocha/tonal-audio-datasets
RUN_ROOT=/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-v1
python3 scripts/prepare_manifest.py \
  --metadata "$SOURCE_ROOT/extracted/yoruba/metadata.csv" \
  --audio-root "$SOURCE_ROOT/extracted/yoruba/audio" \
  --output "$RUN_ROOT/manifests" --language yoruba
```

Use a CPU compute allocation for the full dataset. No GPU is required. A small
CLI smoke run can use `--max-rows 100`; its report explicitly marks prefix scope.
The builder holds accepted metadata in memory, so budget RAM for the full corpus.
The manifest contains paths, not verified audio: no existence, decode, SNR,
clipping, loudness, alignment, or native-speaker tone checks occur in this step.

## Sample existing audio headers

```bash
python3 scripts/validate_audio_headers.py \
  --manifest-dir "$RUN_ROOT/manifests" \
  --output "$RUN_ROOT/audio-header-sample.json" --per-split 30
```

This uses deterministic reservoir sampling separately in each split, reads native
FLAC STREAMINFO, and compares header duration with metadata (default tolerance
0.1 seconds). It reports missing/unreadable files, bad headers, sample rates,
channels, and mismatched durations. It exits nonzero on any sampled failure.
A valid header does not prove the rest of the file decodes or the speech is good.

## Verification and next stages

```bash
python3 -m unittest discover -s tests -v
```

After reviewing stage 1, add full-file decoding/integrity checks, audio duplicate
detection, stratified native-speaker transcript/tone review, and alignment checks.
Choose model-specific resampling and processing only after baseline selection;
retain original recordings. Do not apply unvalidated F0-to-tone thresholds or
treat synthetic Ife audio as human tone ground truth. Keep all transcripts,
recordings, manifests, and per-utterance audit results outside Git; publish only
aggregate counts and code unless the source terms permit more.
