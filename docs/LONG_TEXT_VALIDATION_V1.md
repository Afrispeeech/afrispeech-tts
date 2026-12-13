# Longer Yoruba text evaluation

This development experiment tests whether the step-10,000 EMA checkpoint retains words and endings as input length increases. No new training is submitted. No final test data is accessed, and source manifests and model weights remain unchanged.

The frozen pack contains 30 inputs, three generation seeds, and three inference modes (270 output slots):

| Length band | Inputs | Actual lengths | Origin |
| --- | --- | --- | --- |
| 20–30 words | 10 | 20–23 | Natural validation utterances |
| 31–50 words | 10 | 31–47 | Composites of independent validation utterances |
| 51–80 words | 10 | 51–65 | Composites of independent validation utterances |

The candidate validation source contains no natural utterances over 23 words. Composites therefore test length and sentence transitions; they do not establish performance on naturally coherent long narratives. Component recordings are concatenated with 250 ms gaps solely as a listening reference, explicitly labeled as assembled audio. Composite references must not be used as natural prosody ground truth. Texts previously included in the broader punctuation pack are excluded, as are flagged rows. Lexically identical source rows are deduplicated; components are disjoint within this pack.

## Conditions

- **Whole:** `max_tokens=10000`; verify the actual text-preparation path produces exactly one chunk.
- **Automatic:** the model's default 50-token chunk budget, recording every prepared chunk.
- **Sentences:** split at punctuation followed by whitespace; generate each resulting unit independently from the same voice prompt. Preserve the RNG stream between units and add no silence to generated outputs. Quote-adjacent boundaries may remain together; exact parts are recorded.

All modes use the same checkpoint, voice, tokenizer, EOS threshold (-4), and seeds (20261206, 20261207, 20261208). The experiment applies the narrowly scoped `reviewed_period` input repair; it does not enable global normalization. A seed sets initial generation randomness, not training progress, and matching seeds do not force identical random trajectories after chunk boundaries diverge.

The 90-second cap is a safety bound, not a quality target. Capped outputs must be marked incomplete/indeterminate. Waveforms must be finite and nonzero. Prepared text must preserve the normalized lexical sequence, including Yoruba tone marks. Per-output hashes and metadata hashes support safe resumption. Repetition or omitted words can still occur in an uncapped waveform and require review.

## Run and review

`scripts/evaluate_pocket_long_text.py --root <private-training-root> --mode prepare` freezes metadata and provenance. Generation uses `--mode generate --shard N` for six shards (0–5). Run `--mode collect` only after all shards succeed. Collection checks exact condition coverage, hashes, and the unchanged validation manifest, then exports only review metadata and audio. Private provenance, runtime configs, and source paths are excluded from the review ZIP and public repository.

Start listening at seed one across all three length bands. Rate each mode separately for word coverage, complete endings, repetitions, pace, pronunciation, and tone/phrasing. Compare modes on the same input before checking seed consistency. Report counts by distinct input and length band; three seeds of one text are not three independent sentences. Choose the next training intervention only after identifying the remaining failure pattern.

Prepared metadata SHA-256: `9897ea37bbb67ba92244e8e7b22083588bca4ce303a03614adabc7bdd30f3d41`.

Initial generation array: `55545202`; dependent collector: `55545203`. Scheduler status and listening quality are tracked separately. Successful job completion does not certify linguistic quality.
