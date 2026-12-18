# Matched Yoruba review and joint-language alignment preparation

The step-11,000 pacing experiment now has matched development inference. Eight frozen validation texts (two 20-word regression controls and six 31–65-word passages), three seeds, B/C generation, RAW/EMA, and two arms yield 192 new outputs. The original step-10,000 EMA recordings are historical references, not a matched RAW baseline. Inputs, voice, tokenizer, EOS threshold and preparation policy are pinned; no pause insertion, stretching, denoising or pitch modification is applied. Actual prepared text chunks must preserve the source lexical sequence, including written tones. This does not prove the model spoke every word or used correct tones. Source recordings are never rewritten.

Generation array `55880819` and collector `55880820` completed. All 192 outputs passed finite/nonzero waveform checks, exact condition coverage and file hashes. No output reached the 90-second cap. Pack metadata SHA-256: `2a42c4815903c0b9da63f4873e3e2037c52ba63d8d758796305ba2d1a3048b9f`. The comparison remains a development listening experiment; neither checkpoint is promoted by validation loss, duration, or technical completion alone.

## Reversible data handling

Cleanup array `55880821` reused the existing duplicate-label analysis and candidate policy. Igbo exclusions were 6,123 label-consistent exact duplicate rows, 26 digitally silent rows, and two persistently unreadable FLAC recordings. Hausa exclusions were 12,797 label-consistent exact duplicates, 13 digitally silent rows, and one persistently unreadable FLAC. Failures were rechecked, reasons recorded, and source files preserved. Other amplitude, clipping or edge flags remain review cues rather than universal exclusion rules. Candidate selection does not establish native transcription/tone correctness.

Only identical decoded audio with matching speaker and transcript labels is collapsed. Tone-only transcript differences remain conflicts. Different recordings of the same words are preserved, and exact-audio speaker/transcript ambiguity is quarantined. This does not equate repeated text across different speakers with duplicate audio.

The joint decoded-audio index compares all three original audit indexes, then checks retained candidates. The first attempt `55881067` stopped because audit software differed. The successful check `55881196` requires identical canonical digest policy and decoder versions, records all software versions, and verifies 12 stored audio hashes per language by re-decoding in the current environment. Yoruba used NumPy 1.26.4; Igbo/Hausa used 2.2.6. Both used soundfile 0.13.1 and libsndfile 1.2.2; canonical float32 serialization does not transform the decoded samples. All 36 bridge samples matched.

Five exact-audio groups span languages in the raw audits, and none span splits. None survive the earlier language cleanup, so this additional stage excluded no further rows. Joint candidates retain 492,970 Yoruba, 480,078 Igbo and 568,996 Hausa rows, across all splits. Surviving speaker/prompt cross-split groups and decoded-audio conflict groups are zero. A shared speaker within a split and two shared prompt groups across languages remain; those are not themselves leakage. The checks cover exact hashes, not perceptual near-duplicates.

## Alignment preparation

Job `55881242` prepared approximately 100 declared training hours and 200 validation recordings per language from unflagged 2.4–12-second candidate utterances. Training rows are 91,169 Yoruba, 90,109 Igbo and 98,089 Hausa. This is a bounded, balanced starting selection, not a claim that other retained data is unusable.

The Yoruba preparation reused 90,393 existing training alignments and all 200 validation alignments only when path, transcript and duration matched. It recorded old aligned-manifest hashes. Pending alignment rows remain explicit: 776 Yoruba training rows, 90,109 Igbo training plus 200 validation rows, and 98,089 Hausa training plus 200 validation rows. No timings were invented or interpolated.

The pinned MMS-1b-all base revision `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd` is reused with explicitly selected `yor`, `ibo`, and `hau` adapters. Igbo and Hausa adapter checksums are verified. The wrapper checks vocabulary identity and every selected adapter/head tensor against the loaded model before alignment, avoiding accidental use of a newly initialized language head. Source transcripts remain unchanged; language conditioning tags are not inserted into forced-alignment text.

Calibration array `55881243` ran 30 training and 30 validation recordings per language. Technical gates accepted Yoruba 60/60, Igbo 60/60, and Hausa 59/60. One Hausa recording was quarantined because a spoken word lacked a timing; no replacement timing was fabricated. Validated timing order/crop geometry is not independent proof that all words are audible or tones are correct. Native review and full alignment remain subsequent gates.

The final product target remains one shared Yoruba–Igbo–Hausa TTS checkpoint. These language-specific ASR heads are alignment tools, not three final TTS models. Full joint training is not ready: full accepted alignments, shared tokenizer/embedding compatibility, learned non-spoken language conditioning, balanced training, and per-language coverage/tone evaluation remain required.
