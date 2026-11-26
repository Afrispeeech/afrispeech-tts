# Yoruba MMS evaluation scorecard

Fixed diagnostic pilot: **30 held-out prompts**, 30 distinct reference speaker IDs. MMS is unchanged; no Afrispeech training occurred. Source audio and previous manifests are preserved.

| Operational measure | Result |
| --- | ---: |
| Completed finite, nonzero synthesis outputs | 30/30 |
| All-zero synthesized files | 0 |
| Synthesized files with samples above full scale | 0 |
| Mean near-full-scale sample fraction | 0.000000 |
| Aggregate CPU model-forward RTF | 0.416 |
| Median / p90 model-forward RTF | 0.408 / 0.432 |
| Generated audio / model-forward time | 85.664 s / 35.616 s |

Timing uses two CPU threads on one HiPerGator node. It excludes checkpoint loading, tokenization, and file I/O; it is not target-device or end-to-end latency.

| Provisional Whisper score | Original recordings | MMS synthesis |
| --- | ---: | ---: |
| Tone-preserving CER | 83.48% | 56.66% |
| Tone-preserving WER | 129.71% | 98.55% |
| Tone-insensitive diagnostic CER | 69.76% | 42.37% |
| Tone-insensitive diagnostic WER | 119.57% | 93.12% |

**These ASR scores are not a pass/fail gate.** Recognition is poor on the original recordings too. References are not yet native-certified, and Whisper is not calibrated on checked Yoruba audio. A lower synthesized-speech error rate does not establish better-than-human speech or correct tones. WER can exceed 100% because insertions count as errors. Tone-insensitive scoring removes acute/grave marks but retains underdots.

| Unaligned acoustic diagnostic (median per clip) | Original recordings | MMS synthesis |
| --- | ---: | ---: |
| Duration (seconds) | 3.570 | 2.648 |
| Low-energy fraction | 0.241 | 0.142 |
| Within-clip pitch spread (semitones) | 6.200 | 6.710 |

Low energy is a fixed-amplitude measurement, not VAD or an exclusion rule. Pitch spread is not tone accuracy. The voices differ and the signals are not syllable-aligned.

1 reference recording(s) had no voiced pitch frames estimated and need manual inspection; none were automatically excluded or relabeled. All prompts remain in the scorecard.

**Still pending:** native transcript/tone verification, calibrated Yoruba ASR, validated tone error rate, syllable-aligned normalized pitch errors, confirmed repetition/truncation judgments, and target-device memory/latency. The immediate next gate is a checked Yoruba evaluation set and a reviewed training pilot.

Acoustic and ASR reports are joined only after their hashes and item counts agree. Per-record audio/text/ASR results remain private. See [evaluation protocol](EVALUATION.md) for normalization and limitations.

Run completed on 2026-11-26. CPU job `52932425` and final ASR job `52933117` completed with exit code 0. All 19 Python tests passed locally and on HiPerGator. The initial ASR run `52932426` was preserved; rerunning after removing an invalid EOS-completion diagnostic produced identical score totals.
