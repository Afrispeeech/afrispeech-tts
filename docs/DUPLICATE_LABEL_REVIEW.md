# Duplicate speaker/transcript comparison

The exact decoded-audio duplicate groups were joined back to their original
manifest speaker IDs, raw transcripts, normalized transcripts, and audio metrics.
Tone accents and vowel underdots were preserved in transcript comparison.

| Group classification | Groups | Manifest rows |
| --- | ---: | ---: |
| Same speaker ID and normalized transcript | 2,523 | 9,872 |
| Different speaker IDs, same normalized transcript | 0 | 0 |
| Same speaker ID, different normalized transcripts | 0 | 0 |
| Different speaker IDs and normalized transcripts | 1 | 2 |

The one differing-label group contains two digitally silent recordings. This is
not evidence of two different people independently producing identical speech.
The other 2,523 groups carry consistent speaker/transcript labels. Their 9,872
rows contain 7,349 additional exact copies beyond one per group. They are
candidates for retaining one copy after quality review, not automatically
certified clean recordings.

No exact decoded duplicate group crosses dataset splits. Same sentences recorded
with different audio are outside this duplicate report and are not targeted for
removal. In general, a speaker-ID disagreement is a labeling issue to investigate,
not proof of which real person spoke.

## Review artifacts and safeguards

- Full private group comparison: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-audio-audit/2026-11-23-v1/duplicate-labels-v1/groups.jsonl`.
- Human review sample: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-audio-audit/2026-11-23-v1/duplicate-labels-v1/review_sample.jsonl` (21 groups).
- Aggregate summary: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-audio-audit/2026-11-23-v1/duplicate-labels-v1/summary.json`.
- CPU analysis job: `52522863` (completed, exit 0).
- Duplicate input SHA-256: `f562fa90cc15891b27d9120f0c6115aca9ec35b929bdd1cf28a337e337827548`.

The review sample includes up to 20 groups per classification, sampled with seed
20261123. Decisions, accepted speaker ID, accepted transcript, reviewer ID, and
notes start unset. No listening judgments have been fabricated.

Manifest hashes, duplicate memberships, decoded hashes, and group accounting
were checked before analysis completed. Ten tests passed locally and on
HiPerGator, including source-manifest mismatch detection and tone-preserving
label comparison.

**No audio files, labels, or training manifest rows were changed or removed.**
Per-member speaker IDs, transcripts, and audio paths remain on orange. GitHub
contains only this aggregate report and the analysis code.

## Reproduce

```bash
.venv-audit/bin/python scripts/analyze_duplicate_labels.py \
  --manifest-dir /path/to/manifests \
  --merged-dir /path/to/audit/merged \
  --shard-root /path/to/audit \
  --output /path/to/new-duplicate-label-review
```

Comparison uses NFC, whitespace collapse, and case-folding. It retains tone
accents and vowel distinctions. Diagnostic categories for accent-only and
punctuation-only differences do not automatically correct labels. The decoded
float32 duplicate hash has the limitations documented in [audio methodology](AUDIO_AUDIT.md).
