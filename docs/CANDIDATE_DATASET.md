# Reversible candidate selection and quality review

`scripts/build_candidate_dataset.py` creates a new versioned candidate dataset
from completed metadata, audio-audit, and duplicate-label stages. It does not
edit, move, or delete source recordings, old manifests, or source labels.

## Selection policy

1. Retry every original read/decode failure and save diagnostics. Quarantine
   those IDs from this candidate version; even successful retries need resolution
   before reinstatement. If ffmpeg is available, record a separate decode test;
   otherwise the report explicitly says an independent decoder is unavailable.
2. Exclude digital silence: all decoded samples are exactly zero. This is an
   objective content failure, not a subjective quiet-voice threshold.
3. Quarantine unresolved speaker/transcript conflicts within exact-audio groups.
4. For label-consistent exact decoded duplicate groups, retain the
   lexicographically smallest utterance ID and log the remaining IDs with their
   representative. Cross-split duplicate groups must be resolved upstream first.
5. Retain all other metadata-eligible, decoded rows. Keep their provisional
   quality flags for review. No automatic clipping, low-RMS, long-pause, SNR,
   or integrated-loudness rejection rules are applied.

The original split and raw/normalized transcripts are preserved. Selection only
removes rows from a new manifest, so the source speaker/prompt separation is
preserved. New fields mark the rows as candidates pending linguistic and quality
review, not approved training examples.

## Outputs

- `manifests/{train,validation,test}.jsonl`: enriched candidate rows.
- `excluded.jsonl`: every excluded ID and its primary reason; duplicate entries
  also record the representative ID and decoded-signal digest.
- `failed_file_investigation.json`: repeat decoder results, sizes, signatures,
  and optional independent-decoder diagnostics for the original failures.
- `report.json`: row accounting, counts/hours/speakers by split, candidate flags,
  review sample populations, and pending-review status.
- `selection.sqlite`: private join index; never commit it.
- `quality-review/listen.html`, `audio/`, and `items.jsonl`: a private playable
  review sample with original audio copies and unset decision fields.

Output directories must be new. Success markers are written only after input
manifest hashes, audit coverage, duplicate membership, and row accounting agree.
Do not interpret a success marker as approval of tone, transcripts, or speech
quality. Prepared data and listening packs stay outside Git.

## Run on a CPU compute node

```bash
.venv-audit/bin/python scripts/build_candidate_dataset.py \
  --manifest-dir /path/to/original/manifests \
  --shard-root /path/to/completed/audio/audit \
  --label-dir /path/to/completed/duplicate/label/review \
  --allowed-audio-root /path/to/original/audio \
  --output /path/to/new/versioned/candidate/run \
  --sample-size 8
```

## Listening review

Sampling is deterministic, with up to eight retained recordings per observed
flag plus an unflagged control category. A recording sampled under multiple flags
is copied once and lists all its sampling categories. This is a diagnostic
sample, not a statistically powered estimate of corpus-wide perceptual quality.

Open `listen.html` alongside its relative `audio/` folder. Use a comfortable,
consistent playback volume. Record judgments in `items.jsonl`; the static page
does not save answers. Judge audible clipping, whether pauses are problematic,
and recording usability. Intelligibility/transcript/tone judgments require
appropriate language knowledge and remain unset until reviewed. Quiet speech
and pauses are not automatically defects.

The sample must be listened to before treating numerical flags as validated
exclusion criteria. Do not change the source waveform to make the sample sound
better; processing/export experiments belong in separate model-specific runs.
