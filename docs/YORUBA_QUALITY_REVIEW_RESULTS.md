# Yoruba listening review results - 2026-11-24

The project owner accepted 26 clips and rejected 13 clips reported as silent from the 39-recording sample. All 39 belonged to the training split. Retained clip bytes match the original review archive; reviewed source audio SHA-256 values were verified before applying decisions.

HiPerGator job `52602573` completed successfully. The new candidate version is `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/yoruba-candidates/2026-11-24-user-review-v1`.

| Split | Previous rows | Retained rows | Rejected in this review |
| --- | ---: | ---: | ---: |
| train | 490,030 | 490,017 | 13 |
| validation | 1,332 | 1,332 | 0 |
| test | 1,621 | 1,621 | 0 |

Total retained: **492,970**. Audio-quality review remains pending for **492,944** retained recordings. Transcript, language, and tone review remains pending for all retained recordings. This is a candidate dataset, not a certified training-ready release.

Only these 13 reviewed IDs were newly excluded. Other quiet recordings remain pending review. No source audio or previous manifests were changed. The private decision ledger, exclusions, source hashes, new manifest hashes, and aggregate report are stored alongside the dataset. See [review procedure](QUALITY_REVIEW.md) for scope and validation.

Validation: all 13 data-preparation tests passed locally and on HiPerGator, including explicit decision scope and provenance failures. The output row totals and completion markers were checked after the job.
