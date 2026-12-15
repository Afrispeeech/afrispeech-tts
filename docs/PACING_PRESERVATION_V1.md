# Sentence-spacing preservation experiment

The current owner reviews show complete words and endings for B and C on two additional passages, but B was fast in all four rated comparisons and C was fast in two. The experiment below isolates inter-sentence spacing rather than changing model sampling or stretching speech.

Six existing development inputs are used: displayed Texts 11, 23, 21, 12, 13, and 22 (31–65 words), each at seeds 20261206, 20261207, and 20261208. Three previously reviewed cases are regression controls, and three additional cases test transfer. All are composites of independent validation utterances; assembled references are not natural continuous-prosody ground truth. The checkpoint stays at step 10,000 EMA, with the same voice, tokenizer and EOS threshold (-4). No training or final test access is involved.

Four conditions give 72 listening outputs: unchanged B automatic chunking, unchanged C sentence calls, C with an additional 120 ms at eligible joins, and C with an additional 240 ms at eligible joins. These are experimental pause increments, not linguistic targets. No pause is added at the beginning or end. No within-sentence time stretching, pitch modification, denoising, normalization, crossfade or trimming is applied.

## Preservation gate

The existing C WAV does not include sentence-boundary sample offsets. Each C synthesis is therefore reproduced with the same model, settings and RNG sequence while recording individual sentence lengths. The reproduced decoded PCM16 waveform must match the previously reviewed C waveform sample for sample. If it does not, generation fails rather than estimating sentence boundaries.

Only quiet joins are eligible: the 10 ms windows on both sides must have RMS <= -35 dBFS and the adjacent endpoint amplitudes must be <= 0.01. Other joins are skipped and documented. All original PCM samples are retained in their original order. Inserted regions contain only zeros. Removing those exact inserted regions must recover the baseline PCM byte for byte. The saved WAV is decoded and checked again after export. This preserves the existing acoustic realization within each sentence, including any pre-existing tone or pronunciation errors; it does not certify that those tones are correct.

Three unit tests cover original-sample recovery, skipping loud/abrupt joins, and rejecting inconsistent segment lengths. Audio checks and human quality judgments are kept separate. Neither C nor added silence restores words already missing from the baseline. Added silence can create overly long pauses or alter perceived phrase grouping, so listening review remains necessary. This first experiment cannot correct rapid articulation inside a sentence.

The generation array is 55782715 and the dependent collection job is 55782716. Successful collection requires all three reproduction shards, 72 exact condition slots, matching hashes, and unchanged original references. Private audio and per-utterance text stay outside the public GitHub repository.

Review full coverage and endings first, followed by natural sentence spacing, within-sentence pace, phrasing, and unwanted clicks. Compare the zero-pause C control against both increments at the same text and seed. Keep B as a separate control. Report seed results by distinct passage; repeated seeds are not independent texts. Do not interpret a longer waveform alone as better speech or enable a global pause rule from one preferred example.
