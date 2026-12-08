# Broader punctuation validation: development pack v2

This experiment extends the owner-reviewed punctuation finding without changing training data, model weights, or global inference behavior. It uses the same step-10000 checkpoint, tokenizer, voice recording, CPU inference settings, and EOS -4.

## Design

Five distinct source inputs are included: the earlier naturally malformed example and four additional eligible validation sentences not in the prior six-prompt listening pack. New inputs come from the original 1,332-row validation manifest, whose recorded hash is checked. Final test data are not used. Additional references are not assumed linguistically correct; the review page asks whether the reference matches the source text.

Each input is evaluated under three seeds (20261206, 20261207, 20261208) and both raw/EMA weights. Conditions are untouched source input, an internal exclamation-plus-period stress input, and the opt-in period repair. The four new inputs originally contain comma boundaries; their corruption is synthetic and clearly labelled. Repairing the synthetic sequence to a period changes phrasing relative to the original comma and is not an exact restoration of original punctuation. The helper makes no change when applied directly to those four untouched source texts.

The original reviewed input additionally tests keeping the exclamation and removing its extra period. All conditions retain exact word/tone sequences. Identical input strings within one seed/weight reuse the same clip; duplicate entries are not independent generated samples.

## Completed checks

Both generation jobs and collection completed with exit code 0. The pack contains 96 condition entries, 90 unique model clips, and five human references. Every generated output is finite and nonzero and no entry hit the 20-second safety cap. Metadata/audio hashes and complete model/seed/condition coverage are checked. The original validation manifest hash is rechecked after generation and remains unchanged.

Four new tests cover exact Unicode word preservation, period restoration identity, comma-versus-period distinction, the exclamation-preserving control, and rejection of malformed no-op controls or absent boundaries. The original datasets and previous review packs remain preserved. Global punctuation repair stays disabled.

## Review protocol

Start with EMA, the first seed, and the four new inputs. The page offers the other seeds and raw weights for consistency checks. A is the stressed input; B is the period repair using the same model and seed. Compare complete word coverage, endings, speaking rate, and phrasing. Flag a reference/text mismatch separately. Inspect the untouched source generation and exclamation control when needed.

Export `afrispeech-pocket-punctuation-validation-review.json`. Ratings are keyed by input, weights, and seed, and the metadata checksum binds them to exact inputs and checkpoint settings. Report outcomes per input and seed; these repeated conditions are not 30 independent sentences. No automatic duration-based quality score is used. W&B records scope and descriptive durations only; human review is still pending.

Further rollout requires positive coverage evidence without new omissions, repetitions, or unacceptable phrasing. This pack alone does not validate general Yoruba tone accuracy or all possible punctuation patterns.
