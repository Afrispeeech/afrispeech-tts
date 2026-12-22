# Igbo and Hausa: 10,000 to 20,000 steps

Owner listening feedback: 10,000-step speech is better, but some words are still missing. Both independent models are receiving another 10,000 supervised optimizer steps. Data, tokenizers, effective batch 8 × 8, constant learning rate 2e-4, EMA decay 0.999 and the objective remain unchanged. RL stays disabled, and no timing/pitch edits are used to conceal omissions.

Training array `56338594` runs Igbo as task 0 and Hausa as task 1, each on one L4 with a 24-hour wall-time ceiling. Both runtime checks confirmed model step 10,000, optimizer step 10,000, EMA presence and the original learning rate. Each language has an isolated `continuation-20000` output and its own online scalar W&B run. Original 10,000-step checkpoints remain intact. Final finite-state and inference-reload verification is required at step 20,000.

The bounded transition map now includes 10,000→20,000 alongside the existing transitions. Defaults remain unchanged. Policy tests reject wrong source steps, unsupported targets, altered data, batch size or learning rate, and RL. The independent alignment/tone-preservation regression tests also pass.

Comparison prepare `56338747`, generation array `56338748`, and collector `56338749` depend on successful training and final verification. They generate 96 new RAW/EMA samples from the same 16 natural validation texts, three seeds, voice recordings, tokenizer, EOS −4 and automatic chunking. The corresponding 96 historical 10,000-step recordings are copied byte-for-byte. Human references, written words and tone marks stay unchanged; final-test data is not introduced.

The `raw-ema-20000-review-v1.zip` artifact will include the comparison app, reports, references and generated WAVs. `web/language-20000-review/` uses separate review storage/export identifiers and labels the current and historical checkpoints correctly. Fixture-based UI checks cover four model players, language/text/seed switching, Unicode notes, persistence and export/import; they are not actual 20,000-step audio results. Real audio checks and `_WEBAPP_READY` occur after training.

The existing hosted 10,000-step page remains current until the completed new pack is fetched, verified and published. More training and lower objective loss do not establish complete words, accurate tones or natural phrasing; the next listening review must assess those outcomes. Live state is recorded in `continuation-20000-state.json` outside public Git.
