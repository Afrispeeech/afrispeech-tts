# Automated Yoruba TTS evaluation

The first automated scorecard uses the fixed 30 test-split prompts from native-review sample `2026-11-24-v1` (seed `20261124`), one prompt per selected speaker ID. They originate from speaker/prompt-separated candidate version `2026-11-24-user-review-v1`. The training split is not synthesized or scored in this pilot. References have passed audio selection but their transcripts and tones are not yet native-certified.

## Acoustic and timing run

`scripts/run_mms_baseline.py --limit 30` synthesizes every test prompt with the cached, unchanged MMS Yoruba checkpoint, using two CPU threads and seed `20261124`. It preserves the checkpoint's 16 kHz output rate. The report records revision, package versions, generated IDs, token sequences, waveform validation, and per-prompt model-forward timing.

`scripts/evaluate_tts.py` checks the exact input JSONL hash, prompt IDs/text/splits, and path boundaries. It reads the matching natural/generated waveforms without changing either. It saves per-item SHA-256 values, private acoustic records, pitch tracks, aggregate diagnostics, and a completion marker.

| Measure | Meaning and limitation |
| --- | --- |
| Real-time factor (RTF) | Model-forward seconds / generated audio seconds. Also report aggregate RTF, median, and p90. CPU timing excludes checkpoint loading, tokenization, and file I/O; it is not end-to-end or target-device latency. |
| All-zero/over-full-scale files | Digital waveform failures. Near-full-scale samples are also measured, but do not establish audible clipping. Successful synthesis does not rule out repeated or omitted words. |
| Generated/reference duration ratio | A length diagnostic. Different speakers can speak at different rates, so this is not a syllable-aligned duration-error score. |
| Low-energy fraction and intervals | Nonoverlapping 20 ms RMS frames at or below -40 dBFS; internal intervals of at least 0.2 s are counted. This is amplitude-dependent, not VAD, SNR, or a validated silence/quality rule. |
| F0 median and p10-p90 range | `librosa.pyin`, 50-600 Hz, 1024-sample frame, 160-sample hop at 16 kHz. Reference analysis copies are resampled in memory. Report pitch spread in semitones within each utterance. Estimator errors and octave errors remain possible. |
| Voiced-frame fraction | A pitch-estimator diagnostic, not an aligned voiced/unvoiced error rate. |

Natural and synthesized speech have different voices. This version deliberately does not compute raw cross-speaker F0 RMSE, unaligned waveform errors, or automatic H/M/L tone accuracy. Syllable alignment, speaker-normalized contour comparison, and checked tone targets are required for the intended tone/prosody evaluation.

## Independent ASR check

`scripts/evaluate_asr.py` uses the cached Whisper large-v3 checkpoint independently of MMS. It transcribes both the original recordings and generated speech with language `yoruba`, task `transcribe`, greedy decoding, and no reference-text prompt. Each audio hash must still match the acoustic-stage record. Audio is resampled only in memory to 16 kHz. This pilot accepts finite mono clips up to 30 seconds. Returned EOS presence is not interpreted as decoding completion: Transformers Whisper postprocesses the sequence, so this is not a valid truncation test.

Two scoring policies are reported for each side:

1. **Tone-preserving CER/WER:** NFC Unicode, casefold, punctuation replaced by whitespace, repeated whitespace collapsed. Diacritics and underdots are preserved. CER uses Unicode codepoints, including spaces, rather than grapheme clusters.
2. **Tone-insensitive diagnostic CER/WER:** the same policy with acute/grave combining marks removed. Underdots remain. This secondary score can reveal orthographic-tone sensitivity; it cannot establish correctness of spoken tones.

CER/WER = (substitutions + deletions + insertions) / reference units. Corpus scores sum errors and reference units before division; they are not averages of per-utterance rates. Scores can exceed 100%. Empty references have no defined rate. No ASR output is treated as a corrected training transcript.

Natural-audio scores show the combined effect of recognizer limitations, transcript issues, recording conditions, and speaker variation. They are not an exact estimate of ASR's intrinsic error and are not subtracted as a correction from the synthesized-speech scores. Until a checked Yoruba calibration set is available, all ASR-based results remain provisional.

## Still pending

- Native-certified lexical-tone targets and a validated tone recognizer.
- Syllable-aligned normalized pitch-contour error/correlation and pause/duration error.
- Confirmed repetition, omission, and truncation judgments.
- A larger fixed benchmark, uncertainty estimates, and separate language-specific scorecards.
- Deployment-device latency, memory, and model package size after export.
- Predicted MOS calibration against Yoruba listener judgments, if used.

## Reproduce

Run synthesis and acoustic analysis on CPU compute nodes; use a GPU allocation for large-v3 ASR. Fresh output directories are required.

```sh
python scripts/run_mms_baseline.py --checkpoint /cached/mms-tts-yor \
  --items /private/frozen-sample/items.jsonl --output /new/run/synthesis --limit 30
python scripts/evaluate_tts.py --baseline /new/run/synthesis \
  --items /private/frozen-sample/items.jsonl --output /new/run/acoustics \
  --allowed-audio-root /source/audio
python scripts/evaluate_asr.py --evaluation /new/run/acoustics \
  --checkpoint /cached/whisper-large-v3 --output /new/run/asr --device cuda
```

The CPU analysis dependencies are in `requirements-evaluation.txt`; synthesis and ASR also require a compatible torch/transformers environment. Reports record the packages actually used. Source audio, prompts, ASR transcripts, pitch tracks, and per-item results stay in private storage. Only code, tests, and aggregate results belong in Git.

## Validation and references

The metric tests check known edit operations, pooled scoring, Unicode equivalence, preservation of underdots, quiet nonzero versus all-zero audio, internal/edge low-energy intervals, recovery of a known 220 Hz test signal, unvoiced handling, and prompt-provenance rejection.

- [pYIN implementation and parameters](https://librosa.org/doc/0.11.0/generated/librosa.pyin.html)
- [Whisper large-v3 official model card](https://huggingface.co/openai/whisper-large-v3)
- [Hugging Face CER metric](https://github.com/huggingface/evaluate/blob/main/metrics/cer/README.md)
- [Yoruba intonation modelling](https://www.isca-archive.org/interspeech_2014/niekerk14_interspeech.pdf)
