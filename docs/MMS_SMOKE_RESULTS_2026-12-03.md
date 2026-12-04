# MMS Yoruba technical training smoke - 2026-12-03

The isolated training setup completed a 20-step technical smoke test on 16 pilot training recordings and two internal-development recordings. This is an experimental pipeline check on linguistically unverified data, not a quality-evaluated Afrispeech release.

| Check | Result |
| --- | --- |
| Isolated environment | Python 3.10.8, torch 2.5.1+cu124; pip check passed |
| Test suite | 24 tests passed locally and on HiPerGator |
| Cython monotonic alignment | Compiled in a separate trainer copy; path test passed |
| Initial converted checkpoint | Reload passed; original generator parameters exactly preserved |
| Dataset export | 142 training / 14 internal-development clips, separate 16 kHz derivatives |
| Smoke training | 20 steps, batch size 2, constant learning rate 2e-5, one NVIDIA L4 |
| Loss/weight checks | All captured scalar metrics and saved floating-point weights finite |
| Training checkpoint | checkpoint-20 saved |
| Reload | Final training model and extracted inference model both passed |
| Parameter update | 762 generator parameter tensors changed |
| Source integrity | All 156 source-audio hashes and three candidate-manifest hashes rechecked |
| Linguistic approval | Pending |

CPU preparation job `54097494` and corrected GPU smoke job `54098609` completed with exit code 0. The GPU job took 63 seconds including setup and verification. The initial job `54098046` stopped before optimization because of a zero-warmup/linear-scheduler incompatibility; the corrected run used a fresh output directory and a constant scheduler. Both attempts are preserved privately.

Reloaded inference generated nonempty, finite, nonzero before/after clips at 16 kHz using the same seed and prompt. Their durations were 2.368 and 2.848 seconds. These values are technical checks, not pronunciation or tone scores. Optimizer-state resume was not tested, and no linguistic improvement is established.

Private run root: `/orange/ufdatastudios/c.okocha/afrispeech-prepared/tts/mms-training-setup/2026-12-03-v1`. Final experimental weights are in `smoke-output-v2`; the reload report and before/after audio are in `smoke-verification-v2`. The original MMS baseline, source audio, and earlier manifests remain intact. No weights, transcripts, or audio were uploaded to GitHub or the Hub.

See [setup and reproduction](MMS_TRAINING_SETUP.md). The next research stage is a deliberately sized experimental pilot run with fixed evaluation and clear linguistic-review limitations; this smoke result alone does not approve longer training or release readiness.
