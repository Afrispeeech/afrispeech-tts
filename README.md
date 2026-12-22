# Afrispeech TTS

Text-to-speech research within [Afrispeech](https://github.com/Afrispeeech/afrispeech).

## Scope

Build and evaluate speech synthesis for Nigerian English, Nigerian Pidgin, Yorùbá, Igbo, and Hausa, including natural pronunciation, tonal accuracy where applicable, and code-switching.

## Status

Yoruba supervised Pocket experiments have reached 11,000 steps, with matched control-versus-pacing listening comparisons prepared. Independent Igbo and Hausa models completed 10,000 steps and are continuing to 20,000 after listening review found improvement with remaining word omissions. Each language uses its own tokenizer and checkpoint. No production Afrispeech checkpoint is released; native linguistic review remains pending.

## Initial milestones

1. Inventory licensed, consented speech paired with checked transcripts.
2. Establish speaker-disjoint evaluation sets and native-speaker review.
3. Select and reproduce a baseline before adaptation.
4. Evaluate intelligibility, naturalness, pronunciation, speaker similarity where relevant, and inference latency by language and speech variety.

## Intended layout

Add `configs/`, `scripts/`, `docs/`, and small data manifests as implementations become available. Store recordings, generated audio, and checkpoints outside Git.

## Datasets

Inventory checked on **2026-11-16** in the HiPerGator tonal collection:

```text
/orange/ufdatastudios/c.okocha/tonal-audio-datasets/
```

There are **16 named dataset/resource entries**:

- **8 speech resources with data files present**, including one synthetic corpus.
- **1 downloaded text archive** (COMPRISE BBC Topics).
- **7 empty or metadata-only entries** whose data download is not verified.

These are resource counts, not a claim that all 16 are downloaded, unique,
fully validated, or ready for TTS training. Archives and Parquet shards were
identified on disk; their presence alone does not establish completeness or
quality. Paths in the table are relative to the collection root above.

| # | Dataset/resource | Languages | Relative path | Local status |
| --- | --- | --- | --- | --- |
| 1 | NaijaVoices | Yoruba, Igbo, Hausa | `multi-language/naijavoices` | Parquet shards and extracted audio/metadata present |
| 2 | Crowdsourced Yoruba Speech | Yoruba | `yoruba/crowdsourced-yoruba-speech` | Male/female ZIP archives present |
| 3 | Yoruba Speech Project | Yoruba | `yoruba/yoruba_speech_project` | WAV recordings, transcripts, and processing code present |
| 4 | Kallaama Speech | Wolof, Pulaar, Serer | `wolof/kallaama-speech` | Three speech archives present (wol, fuc, srr) |
| 5 | ASR Dataset Akan | Akan/Twi | `akan/asr-dataset` | ak.tar.gz archive present |
| 6 | Twi Speech-Text Parallel | Twi | `akan/twi-speech-text-parallel` | 11 Parquet shards present |
| 7 | GhanaNLP Twi Multispeaker | Twi | `akan/ghananlp-twi-multispeaker` | 3 Parquet shards present |
| 8 | Ife African Speech & Syllables | Multilingual African languages | `multi-language/ife-african-speech` | Synthetic MP3 audio present; text is not native-speaker validated |
| 9 | COMPRISE BBC Topics | Yoruba | `yoruba/comprise-bbc-topics` | Text archive present; not counted as paired speech |
| 10 | Twi Speech-Text 400k | Twi | `akan/twi-speech-text-400k` | Empty folder; no data files found |
| 11 | BibleTTS | Multilingual; target subsets not yet verified | `multi-language/bibletts` | Empty folder; no data files found |
| 12 | IroyinSpeech | Yoruba | `yoruba/iroyinspeech` | Empty folder; no data files found |
| 13 | OyoBERT Corpus | Yoruba | `yoruba/oyobert-corpus` | Metadata only; corpus download not verified |
| 14 | Yoruba Text C3 | Yoruba | `yoruba/yoruba-text-c3` | Empty folder; no data files found |
| 15 | Kaggle Yoruba Speech | Yoruba | `yoruba/yoruba-speech-kaggle` | Empty folder; no data files found |
| 16 | Wolof A Project | Wolof | `wolof/wolof-a-project` | Metadata only; corpus download not verified |

### Extracted NaijaVoices derivatives

`extracted/yoruba/`, `extracted/igbo/`, and `extracted/hausa/` contain audio
and pipe-delimited `metadata.csv` files. These are derivatives of NaijaVoices,
**not three additional source datasets**. Likewise, `extracted/all_metadata.csv`
is an aggregate, not an additional dataset; check overlap before combining it
with per-language manifests.

The metadata audit on 2026-11-15 found:

| Language | Metadata rows | Declared hours | Distinct speaker IDs |
| --- | ---: | ---: | ---: |
| Yoruba | 622,156 | 614.98 | 1,768 |
| Igbo | 586,931 | 634.59 | 1,808 |
| Hausa | 708,599 | 617.94 | 1,879 |
| Total | 1,917,686 | 1,867.51 | Not deduplicated across languages |

Hours are sums of declared metadata durations, before deduplication, audio
validation, transcript review, and quality filtering. The initial spot check
confirmed the first 30 audio paths per language, not every recording.

### Use in TTS experiments

Preserve source files on orange and reference them through versioned manifests.
Check transcript/audio alignment, speaker splits, orthography and tone marks,
recording quality, and source licensing before including a resource in training.
The Ife corpus documents synthetic MMS-generated speech and unvalidated text;
it must not be treated as native-speaker tone ground truth. NaijaVoices' local
card declares CC BY-NC-SA 4.0 and references commercial waivers; record the
applicable source terms for each experiment and release.

Empty top-level language folders (Bambara, Ewe, Fon, Hausa, and Igbo) are not
additional datasets. The extracted Hausa and Igbo recordings are under
`extracted/`, despite the separate empty top-level language folders.

## Licensing

Project licensing remains to be selected. Upstream code, models, and datasets retain their respective terms.

## Source workspace

Upstream YarnGPT, Pocket TTS, and MMS/VITS implementations are available as
pinned submodules in `third_party/`. See [source setup](third_party/README.md)
for cloning instructions, HiPerGator paths, and model-cache details.

This source setup does not establish a working training environment or verified
inference. Experimental MMS and Pocket calibration checkpoints exist on HiPerGator; no production model has been released.

## Data preparation

The first data-preparation tools support extracted NaijaVoices Yoruba, Igbo, and
Hausa. They preserve raw text and diacritics, validate metadata, create
speaker-separated manifests, and check evaluation prompt overlap. A separate
seeded audio-header sample checks file access and duration metadata.

See [stage 1 instructions](docs/DATA_PREPARATION.md). These checks do not certify
audio quality, transcript alignment, or tone accuracy. Prepared artifacts stay
on HiPerGator outside Git.

Initial run: [Yoruba metadata preparation results](docs/YORUBA_DATA_PREPARATION_2026-11-18.md).

## Audio decoding and native review

Stage-two tools read complete recordings, measure levels and low-level sections,
audit exact decoded-signal duplicates, and verify full shard coverage. Native
review packs leave linguistic judgments unset. These tools do not automatically
certify training readiness or change source audio.

See [audit instructions](docs/AUDIO_AUDIT.md) and
[the November 23 progress report](docs/STAGE2_PROGRESS_2026-11-23.md).

Latest: [completed Yoruba audio audit](docs/YORUBA_AUDIO_AUDIT_RESULTS.md).

Duplicate follow-up: [speaker/transcript label comparison](docs/DUPLICATE_LABEL_REVIEW.md).

Latest candidate data: [Yoruba selection results and quality review](docs/YORUBA_CANDIDATE_RESULTS.md).

Latest completed stage: [native review pack and MMS reference baseline](docs/NATIVE_REVIEW_AND_BASELINE.md).
Latest candidate version: [applied listening review](docs/YORUBA_QUALITY_REVIEW_RESULTS.md).

Automated evaluation: [30-prompt Yoruba scorecard](docs/YORUBA_EVALUATION_2026-11-26.md) and [metric protocol](docs/EVALUATION.md). ASR-based scores remain provisional pending checked Yoruba calibration.

Fine-tuning preparation: [156-clip single-speaker pilot and four reviewer batches](docs/FINETUNING_PILOT.md). A fluent Yoruba reviewer will verify audio, transcripts, and tone marks before training.

Training setup: [isolated MMS environment](docs/MMS_TRAINING_SETUP.md) and [20-step technical smoke results](docs/MMS_SMOKE_RESULTS_2026-12-03.md). This establishes pipeline functionality, not tone accuracy.

Pocket adaptation: [supervised Yoruba setup, checks, and evaluation order](docs/POCKET_TRAINING.md). The 1,000-step pilot completed, and matched listening examples were exported after successful inference reload. Gaussian Z RL remains disabled.

Omission follow-up: [raw/EMA comparisons, real crop audit, and supervised continuation](docs/POCKET_DIAGNOSTICS.md). Owner listening review found missing words and poor tones; no acceptable Yoruba checkpoint has been established.

Next continuation: [5,000 to 10,000 steps with isolated W&B tracking](docs/POCKET_WANDB_TRAINING.md). Job `54527553` is submitted; live W&B cloud tracking is verified, with offline records retained as backup.

Broader inference checks: [five-input, three-seed punctuation validation](docs/PUNCTUATION_VALIDATION_V2.md). Global normalization remains disabled pending review.

Separate-language adaptation: [Igbo and Hausa alignment, tokenizer checks and gated pilots](docs/SEPARATE_IGBO_HAUSA_PILOTS.md). Live job state and artifacts remain on HiPerGator outside Git.

Continuation: [Igbo/Hausa 1,000-to-5,000 training and matched listening comparison](docs/IGBO_HAUSA_CONTINUATION_5000.md).

Further continuation: [Igbo/Hausa 5,000-to-10,000 training and matched listening comparison](docs/IGBO_HAUSA_CONTINUATION_10000.md).

Further continuation: [Igbo/Hausa 10,000-to-20,000 training and matched listening comparison](docs/IGBO_HAUSA_CONTINUATION_20000.md).
