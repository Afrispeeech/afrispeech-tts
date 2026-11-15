# Afrispeech TTS

Text-to-speech research within [Afrispeech](https://github.com/Afrispeeech/afrispeech).

## Scope

Build and evaluate speech synthesis for Nigerian English, Nigerian Pidgin, Yorùbá, Igbo, and Hausa, including natural pronunciation, tonal accuracy where applicable, and code-switching.

## Status

Project scaffold. No trainer, selected architecture, trained checkpoints, or verified language support is released yet.

## Initial milestones

1. Inventory licensed, consented speech paired with checked transcripts.
2. Establish speaker-disjoint evaluation sets and native-speaker review.
3. Select and reproduce a baseline before adaptation.
4. Evaluate intelligibility, naturalness, pronunciation, speaker similarity where relevant, and inference latency by language and speech variety.

## Intended layout

Add `configs/`, `scripts/`, `docs/`, and small data manifests as implementations become available. Store recordings, generated audio, and checkpoints outside Git.

## Licensing

Project licensing remains to be selected. Upstream code, models, and datasets retain their respective terms.

## Source workspace

Upstream YarnGPT, Pocket TTS, and MMS/VITS implementations are available as
pinned submodules in `third_party/`. See [source setup](third_party/README.md)
for cloning instructions, HiPerGator paths, and model-cache details.

This source setup does not establish a working training environment or verified
inference. No Afrispeech model checkpoint has been trained yet.
