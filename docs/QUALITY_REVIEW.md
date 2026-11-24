# Applying listening decisions

The project owner listened to the 39-clip Yoruba quality sample and retained 26 good clips, deleting 13 clips reported as silent from the local review copy on 2026-11-24.

The original review manifest and ZIP were preserved. The manifest matches the archived copy, all retained audio files match their archived bytes, and no unexpected files were present. File presence was interpreted as acceptance only because the owner explicitly described this review procedure. Missing files in other folders must not be interpreted as rejection without equivalent evidence.

| Sampling category | Accepted | Rejected |
| --- | ---: | ---: |
| Unflagged control | 8 | 0 |
| Long low-level edges | 8 | 0 |
| Near full-scale samples | 8 | 0 |
| RMS below -35 dBFS | 2 | 6 |
| Entire file below -40 dBFS | 0 | 8 |

One rejected clip belongs to both quiet categories, so category counts overlap. These decisions apply to the 39 sampled recordings only. They do not justify rejecting every quiet recording or accepting every recording with another flag.

`scripts/apply_quality_review.py` applies a private JSONL decision ledger to a new candidate directory. It verifies source manifest hashes, reviewed audio SHA-256 values, IDs, paths, splits, and transcripts. Duplicate or unknown IDs and non-boolean decisions fail validation. `_SUCCESS` is written only after all decisions and row counts reconcile.

Accepted recordings receive an audio-quality acceptance annotation. Their transcript and tone review remains pending. Rejected recordings are omitted from the new manifests and listed in an exclusion ledger. Unreviewed records retain their previous status and flags. Source audio and previous manifest versions are preserved.

Example:

```sh
python scripts/apply_quality_review.py \
  --source /path/to/previous-candidate \
  --decisions /private/path/review-decisions.jsonl \
  --output /path/to/new-candidate \
  --allowed-audio-root /path/to/source/audio
```

The output includes manifests, the reviewed decision ledger, rejected decisions, a report with source hashes and row counts, and completion markers. Partial output without `_SUCCESS` must not be used. Decision ledgers, transcripts, and audio stay in private storage rather than Git.

Tests cover scoped acceptance/rejection, preservation of unreviewed quiet speech and source files, Unicode tone preservation, and rejection of mismatched provenance.
