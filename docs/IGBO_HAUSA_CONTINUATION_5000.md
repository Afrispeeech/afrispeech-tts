# Igbo and Hausa: continue from 1,000 to 5,000 steps

Owner listening feedback: both 1,000-step models still omit words. Neither checkpoint is accepted for linguistic quality. The next experiment adds supervised training while retaining the existing data, tokenizer, batch/accumulation, learning rate, EMA decay and objective. It does not alter audio pacing or normalize transcripts to hide omissions.

Training array `56203333` runs independent Igbo (task 0) and Hausa (task 1) continuations on one L4 each. Both start at step 1,000 and stop at step 5,000: 4,000 additional optimizer steps per language. Learning rate remains 2e-4; effective batch remains 8 × 8; EMA decay remains 0.999. Validation and checkpoints are saved every 500 steps. Reinforcement learning remains disabled.

`continue_separate_pocket_language.py` binds the original verified checkpoint, optimizer, training/validation manifests, tokenizer, teacher configuration and 1,000-step listening metadata by hashes. Separate output directories preserve the original pilots. Model/EMA and AdamW step-1,000 state are resumed, rather than starting new embeddings or a fresh optimizer. Runtime `_RESUME_VERIFIED` records model step, optimizer steps, EMA presence and the scheduled learning rate. Both live workers passed this gate and initialized online scalar W&B tracking. Final model/EMA/optimizer finiteness and inference reload are checked again at step 5,000.

Only continuation bounds, output location, logging/checkpoint frequency and retention change. Unit checks reject changes to batch size, data, learning rate, target step or RL policy. The existing supervised pilot path retains its original 1,000-step bound.

## Matched comparison after training

The dependency chain is prepare `56203461`, generation array `56203462`, and collector `56203463`. These run only after both training tasks and their final verification succeed. They produce 96 new outputs: eight original natural validation texts per language, three original seeds and both RAW/EMA weight types. The exact source voice recordings, tokenizer, EOS −4, automatic chunking and 30-second limit match the previous pack. No final-test data is introduced.

`export_language_5000_review.py` copies all 96 original 1,000-step outputs byte-for-byte into the new comparison, along with the original human references and voice previews. `export_separate_language_listening.py` retains its original 1,000-step defaults and also accepts an explicit pack/training-directory for the continuation export. The new collector verifies condition coverage, hashes, sample rates and nonempty finite/nonzero audio. Duration caps and PCM export-range counts remain visible; none is treated as a quality score.

The resulting `raw-ema-5000-review-v1.zip` includes a standalone listening app and audio. Its template under `web/language-5000-review/` shows new RAW/EMA beside the corresponding historical recordings for the selected language/text/seed. It adds a same-weight word-coverage improvement rating, keeps the 5,000-step review storage/export separate from earlier ratings, and preserves the existing 1,000-step Site. `_WEBAPP_READY` marks successful app assembly after collection; a submitted dependency is not a completed comparison or a published Site update.

The existing hosted listening page remains the 1,000-step review until the completed 5,000-step pack is fetched, checked and published. Listening must establish whether word coverage and endings improve without damaging pronunciation, tones, pacing or audio quality before any further training decision.

## Completed results

Both continuations completed successfully at step 5,000 in approximately 5h 14m each, with finite model/EMA/optimizer state and successful exported-model reloads. Final validation objective loss was 0.2212 for Igbo and 0.2407 for Hausa; these are not word-error or tone-accuracy scores.

All 96 new outputs and 96 historical outputs are assembled. None of the new recordings hit the 30-second cap. The 210 total WAV files, including text references and voice prompts, passed local hash/header/duration checks. The 96 historical generation hashes match the original pack. Metadata SHA-256: `e7485331e5af8cfd908a41d53e3d7a1626cd5b4220e304831baf40635f8dd22e`. The actual comparison UI passed language/text/seed switching, persistence and JSON export/import checks. Native word/ending/tone quality remains for listening review.
