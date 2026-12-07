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
