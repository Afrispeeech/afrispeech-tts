# Upstream TTS source code

The three upstream implementations are pinned Git submodules. Their original
history and licensing remain intact. Afrispeech-specific integrations should live
outside these directories unless an upstream modification is intentional.

| Folder | Implementation | How it was added |
| --- | --- | --- |
| `yarngpt/` | `saheedniyi02/yarngpt` | Moved from the existing HiPerGator research checkout |
| `pocket-tts/` | `kyutai-labs/pocket-tts` | Fresh official source checkout |
| `mms-tts/` | Hugging Face Transformers VITS | Fresh sparse checkout of the implementation used by HF MMS checkpoints |
| `mms-finetune/` | ylacombe MMS/VITS trainer | Pinned dedicated training source; environment and discriminator conversion pending |

## Clone this workspace

```bash
git clone --recurse-submodules https://github.com/Afrispeeech/afrispeech-tts.git
# For an existing clone:
git submodule update --init --recursive
```

The parent repository records exact upstream revisions so clones can reproduce
the same source versions.

The local MMS source checkout is sparse, containing `src/transformers/models/vits`
and model documentation, plus upstream root files. It is the Transformers
implementation, not Meta's original fairseq training repository. A regular
submodule clone may fetch a larger source tree. Do not treat this subset as a
standalone training package: environment setup and inference validation are
separate steps.

## HiPerGator paths

Workspace: `/blue/ufdatastudios/c.okocha/Afrispeech/afrispeech-tts/`.

The previous YarnGPT location at
`/blue/ufdatastudios/c.okocha/cs-speech-variation/tools/yarngpt`
is a compatibility symlink to this workspace's `third_party/yarngpt`.
The existing YarnGPT environment remains in the old research project.

Local MMS checkpoints are exposed under `models/mms-tts/eng`, `pcm`, and `yor`.
Those ignored symlinks refer to the existing Hugging Face cache. They are local
conveniences, not portable checkpoint distributions. No shared cache was moved.
The absolute targets and source paths are recorded in ignored
`configs/hpg-paths.local.json`.

Model weights, datasets, environments, generated audio, and training outputs
belong outside Git. Dependencies have not been installed and model inference or
training has not been run as part of this source reorganization.

The dedicated trainer and reviewer handoff are described in [the pilot plan](../docs/FINETUNING_PILOT.md). An isolated training environment and a 20-step technical smoke test are now documented in the [training setup](../docs/MMS_TRAINING_SETUP.md). The upstream submodule is unchanged; alignment compilation uses a separate build copy.
