# Yoruba omission diagnostics

The owner reports missing words and unsatisfactory tones in both original Pocket and the pilot. No quality improvement has been certified.

Diagnostic job `54476164` completed successfully. Geometry audit: 90,393 training records, 470,960 eligible boundaries, no cuts inside aligned spans, no target ending before its final aligned word, and no zero-length or overlapping adjacent aligned words. All 60 decoded actual loader crops were finite, matched expected window lengths, and preserved target words through tokenization. These tests do not certify acoustic word boundaries or tone correctness. Six actual source/prompt/target examples were exported.

## Controlled comparisons

Six validation-development prompts, three retained checkpoints, raw and EMA weights, and three stopping thresholds at step 1000 produced 60 finite audio examples. No clip reached the 20-second safety cap. Inference preprocessing preserved the word sequence for every tested prompt. Final test prompts were not used for this sweep.

| Step | Weights | EOS | Mean seconds | Capped |
| --- | --- | --- | --- | --- |
| 800 | ema | -4.0 | 1.640 | 0 |
| 800 | raw | -4.0 | 3.067 | 0 |
| 900 | ema | -4.0 | 1.560 | 0 |
| 900 | raw | -4.0 | 2.640 | 0 |
| 1000 | ema | -4.0 | 1.773 | 0 |
| 1000 | ema | -2.0 | 2.147 | 0 |
| 1000 | ema | -1.0 | 2.707 | 0 |
| 1000 | raw | -4.0 | 3.133 | 0 |
| 1000 | raw | -2.0 | 3.573 | 0 |
| 1000 | raw | -1.0 | 3.747 | 0 |

Raw weights generate longer outputs than EMA at every matched checkpoint, supporting an EMA-lag hypothesis. Duration alone cannot determine deletions, pronunciation, tone, or naturalness. The original 0.999 EMA retains about 36.8% of its initialization contribution after 1000 updates; this is a mathematical observation, not proof of the failure cause. No setting has been selected as the linguistic winner.

## Continuation

Job `54476574` is queued to continue from step 1000 to 5000 total supervised steps, preserving the original run. At this snapshot it is pending on the shared GPU allocation limit, not training. The wrapper checks successful diagnostics, frozen configuration/manifests/tokenizer, model checkpoint hash, optimizer state, and exact resume steps before allowing training. It uses the same learning configuration, with validation and checkpoints every 500 steps. RL remains disabled. Eight project safeguard tests pass.

[Private diagnostic listening app](https://afrispeech-pocket-listening-20261206.partedskunk65.chatgpt.site/diagnostics.html). Record missing words, clipped sounds, lexical tones, intonation, and repetitions separately. Audio and per-recording review metadata stay outside this public repository.

## Applied owner listening review

The owner completed six paired comparisons of step-1000 RAW (A) against step-1000 EMA (B), both EOS -4, on the fixed validation-development prompts. Review metadata matched the exact exported pack. Original comments and transcripts are retained privately on orange; review SHA-256: `087d522dfd11a3ab58ba9fb34cc85d41b28a1f08b33eaf330aac32c067d3bd2b`.

| Criterion | Raw preferred | Tie | EMA preferred |
| --- | ---: | ---: | ---: |
| Sentence coverage | 5 | 1 | 0 |
| Lexical tone | 5 | 1 | 0 |
| Intonation | 5 | 1 | 0 |

Repetition/unwanted speech was marked in EMA on all six comparisons and in both models on one. The owner still reports raw omissions at sentence endings, excessively fast delivery on the longest prompt, and inadequate tone/intonation/stress. RAW at EOS -4 is the preferred comparison baseline for subsequent checkpoints, not an accepted Yoruba model. This unblinded owner review does not establish native linguistic certification or compare other EOS settings. No crop-audio reviews were submitted.

The supervised continuation is now running as job `54476574`; exact model and optimizer resume from step 1000 was verified. Latest observed logged step: 1600. Checkpoint 1500 is saved; its validation objective is 0.33127. No new checkpoint has yet passed listening review. Next comparisons should use the same prompts and voice recording against reviewed step-1000 raw weights, with special attention to complete endings and natural speaking rate. RL remains disabled.

## Step-5000 review driven by owner feedback

Continuation job `54476574` completed at 5000 total steps with exit code 0 in 5h 12m 16s; final validation objective was 0.19594. Export job `54518764` generated 12 matched clips: six raw and six EMA at step 5000, EOS -4. All loaded weights were finite, inference text preprocessing preserved words, and all clips were finite/nonzero without hitting the 20-second cap. These are technical checks, not speech-quality acceptance.

The owner review selects the comparison baseline (step-1000 raw EOS -4), identifies hard cases (especially omitted endings and fast delivery), and defines the next listening criteria. Its six unblinded development comparisons do not supply corrected transcripts, lexical-tone targets, a validated reward model, or an independent test score. No owner comment has been inserted into the training loss, and RL remains disabled. Future transcript/tone changes require checked corrections.

The private app now defaults to step-5000 raw versus the reviewed step-1000 raw setting, with step-5000 EMA available separately. Text, original voice recording, seed, stopping setting, and CPU inference are matched. Added explicit sentence-ending and speaking-rate fields. Existing ratings remain tied to their original prompt/model-pair IDs. New exports identify the immutable review pack and its metadata checksum; per-recording feedback stays private. New checkpoint speech quality remains unreviewed.

## Matched step-10000 listening pack

Export job `54572547` completed 12 examples (six raw, six EMA) from checkpoint 10000. The script verifies the frozen training configuration, checkpoint metadata step, tokenizer and voice hashes, finite loaded parameters, preserved input word sequence, and finite nonzero generated audio. No clip hit the 20-second cap. Source recordings and earlier packs remain preserved.

The app defaults to step-10000 raw versus step-5000 raw, based on owner feedback that 5000 improved over 1000 but remained inadequate. The same six development texts, original voice recording, seed, CPU inference, and EOS -4 are used. Step-10000 EMA is also available. The new export filename is `afrispeech-pocket-10000-review.json`; packet metadata and checksums bind ratings to the displayed variants. Old ratings retain their original prompt/model-pair IDs.

For the 17-word prompt, raw output is 4.56 seconds at step 10000 versus 3.28 seconds at step 5000, against a 7.08-second reference. Step-10000 EMA is 4.40 seconds. These are duration measurements, not confirmation that omitted words, pronunciation, lexical tone, or intonation have improved. Listening review remains pending.

## Applied step-10000 owner review and punctuation probe

The new export metadata matched the exact review pack. Six entries were unchanged earlier step-1000 comparisons; only three entries on two prompts were new. They are not counted as a complete six-prompt step-10000 evaluation. The owner reports that step-10000 EMA speaks the full 17-word sentence, whereas step-5000 raw does not. A separate raw-versus-EMA entry rates both step-10000 outputs too fast but gives no coverage preference. On the 13-word prompt, step-10000 raw and step-5000 raw both omit the ending; step-10000 raw is preferred for tone/intonation on that prompt. No global model winner or native linguistic certification is established. Detailed comments remain private.

The original prepared text contains all words in one model input chunk, so preprocessing did not discard the ending. Punctuation is a hypothesis. Probe job `54585370` compares the original internal punctuation with a period, comma, and no internal punctuation using the same words, voice, seed, step-10000 raw/EMA checkpoints, and EOS -4. Two further tests generate each clause as a separate input. Originals are reused byte-for-byte; other outputs are diagnostic variants, not source-transcript edits or stitched full-sentence results.

All 12 probe clips completed without the 20-second cap. Raw durations: original 2.48s, period 4.16s, comma 4.08s, no internal punctuation 3.92s. EMA: original 2.32s, period 3.92s, comma 4.16s, no internal punctuation 3.68s. The ending alone generates 1.68s in both weight variants. Longer output does not establish restored words; listening and confirmation of whether the human reference includes the ending remain pending. Source audio and training targets are unchanged. Two tests verify word/tone preservation using synthetic Unicode tokens and reject unexpected boundaries.

The private punctuation page exports `afrispeech-pocket-punctuation-review.json` separately from checkpoint reviews. It asks whether the reference contains the ending and records completeness and speed for each condition. Probe metadata hashes preserve exact model/input identities.

## Owner follow-up: punctuation changes did not restore the ending

The owner confirms that the human reference speaks the full ending and reports that the punctuation variants still do not speak it. Punctuation-only normalization is not accepted as a fix; increased output duration did not establish restored coverage. Whether the isolated ending-only clips also fail has been asked separately and remains unresolved.

The reviewed validation record has its last aligned word ending at 3.48s in a 3.54s recording. The loader trim end is 3.54s, retaining the full file; there is no mechanical tail truncation in this example. This numerical check does not independently certify acoustic word boundaries or all training records. The next diagnostic distinguishes isolated-clause generation from full-sentence continuation before choosing an EOS, text-conditioning, or training-data intervention. Original text/audio remain unchanged.

## Structured punctuation review supersedes the earlier broad follow-up

The exported review matched the exact probe metadata/checkpoint hash. It contains eight ratings of full-sentence conditions and no isolated-clause ratings. The original has partial ending coverage in both raw and EMA. Period, comma, and no-internal-punctuation conditions each have complete ending coverage in both weights: six positive repaired-condition ratings on one sentence, not six independent examples. All eight clips are rated natural in speed in this review context; this does not replace the separate 17-word speaking-rate findings. The owner confirms the reference includes the ending. The structured results clarify and supersede the earlier broad chat report that none of the punctuation variants restored it; original feedback remains privately archived.

This supports punctuation sensitivity for the tested sentence, fixed seed, and step-10000 raw/EMA checkpoints. It does not establish a general normalization fix, an EOS mechanism, or a globally accepted Yoruba model. Comments favor pronunciation/intonation in some EMA variants but do not supply an overall model ranking.

Read-only pattern audit: among 90,393 selected training rows, three contain exclamation-plus-period somewhere but none contain the internal pattern before whitespace and another token. Among 200 selected validation rows, the reviewed row is the only internal occurrence. These counts concern the selected manifests, not the entire source collection.

`pocket_inference_text.normalize_inference_text` provides an opt-in `reviewed_period` policy to reproduce the tested internal punctuation repair. It returns the model-input string and an edit trace, preserves exact word/tone sequences, and leaves terminal and URL-like patterns alone. The default policy is off; no global inference pipeline or training transcript was changed. Five tests cover unchanged defaults, Unicode preservation, edit tracing, non-target patterns, idempotence, and invalid policies. Further validation should cover additional development inputs/seeds and a variant preserving exclamation intent before broader rollout.
