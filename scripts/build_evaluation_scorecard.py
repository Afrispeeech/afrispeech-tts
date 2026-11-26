#!/usr/bin/env python3
"""Join completed acoustic/ASR reports into an aggregate-only scorecard."""
import argparse
import json
from pathlib import Path

from evaluate_tts import sha


def build(acoustics, asr, output):
    acoustics, asr, output = map(Path, (acoustics, asr, output))
    if not all((p / '_SUCCESS').exists() for p in (acoustics, asr)):
        raise ValueError('Both evaluation stages must complete')
    a = json.loads((acoustics / 'report.json').read_text(encoding='utf-8'))
    b = json.loads((asr / 'report.json').read_text(encoding='utf-8'))
    if b['evaluation_report_sha256'] != sha(acoustics / 'report.json') or b['evaluation_records_sha256'] != sha(acoustics / 'records.jsonl'):
        raise ValueError('ASR and acoustic provenance mismatch')
    if a['items'] != b['items'] or a['items'] < 1:
        raise ValueError('Evaluation item counts differ')
    result = {'items': a['items'], 'unique_reference_speakers': a['unique_reference_speakers'],
              'split': a['split'], 'mms_revision': a['checkpoint_revision'], 'asr_revision': b['asr_revision_directory'],
              'acoustic_report_sha256': sha(acoustics / 'report.json'), 'asr_report_sha256': sha(asr / 'report.json'),
              'aggregate_real_time_factor': a['aggregate_real_time_factor'], 'rtf_distribution': a['real_time_factor'],
              'generated_duration_sec': a['generated_total_duration_sec'],
              'model_forward_sec': a['synthesis_total_inference_sec'],
              'tts_device': a['tts_device'], 'tts_threads': a['tts_threads'],
              'acoustic_diagnostics': a['acoustic_diagnostics'], 'asr_metrics_provisional': b['metrics'],
              'linguistic_tone_accuracy': None, 'aligned_intonation_error': None,
              'status': 'diagnostic pilot complete; linguistic approval and ASR calibration pending',
              'source_audio_modified': False, 'training_performed': False}
    gen = a['acoustic_diagnostics']['generated']
    ref = a['acoustic_diagnostics']['reference']
    text = '# Yoruba MMS evaluation scorecard\n\n'
    text += 'Fixed diagnostic pilot: **{} held-out prompts**, {} distinct reference speaker IDs. MMS is unchanged; no Afrispeech training occurred. Source audio and previous manifests are preserved.\n\n'.format(a['items'], a['unique_reference_speakers'])
    text += '| Operational measure | Result |\n| --- | ---: |\n'
    text += '| Completed finite, nonzero synthesis outputs | {}/{} |\n'.format(a['completed_synthesis_items'] - gen['all_zero_files'], a['items'])
    text += '| All-zero synthesized files | {} |\n'.format(gen['all_zero_files'])
    text += '| Synthesized files with samples above full scale | {} |\n'.format(gen['files_with_over_full_scale_samples'])
    text += '| Mean near-full-scale sample fraction | {:.6f} |\n'.format(gen['near_full_scale_fraction']['mean'])
    text += '| Aggregate CPU model-forward RTF | {:.3f} |\n'.format(a['aggregate_real_time_factor'])
    text += '| Median / p90 model-forward RTF | {:.3f} / {:.3f} |\n'.format(a['real_time_factor']['median'], a['real_time_factor']['p90'])
    text += '| Generated audio / model-forward time | {:.3f} s / {:.3f} s |\n\n'.format(a['generated_total_duration_sec'], a['synthesis_total_inference_sec'])
    text += 'Timing uses two CPU threads on one HiPerGator node. It excludes checkpoint loading, tokenization, and file I/O; it is not target-device or end-to-end latency.\n\n'
    text += '| Provisional Whisper score | Original recordings | MMS synthesis |\n| --- | ---: | ---: |\n'
    for policy, label in [('tone_preserving', 'Tone-preserving'), ('tone_insensitive_diagnostic', 'Tone-insensitive diagnostic')]:
        for metric in ['cer', 'wer']:
            text += '| {} {} | {:.2%} | {:.2%} |\n'.format(label, metric.upper(), b['metrics']['reference'][policy][metric]['rate'], b['metrics']['generated'][policy][metric]['rate'])
    text += '\n**These ASR scores are not a pass/fail gate.** Recognition is poor on the original recordings too. References are not yet native-certified, and Whisper is not calibrated on checked Yoruba audio. A lower synthesized-speech error rate does not establish better-than-human speech or correct tones. WER can exceed 100% because insertions count as errors. Tone-insensitive scoring removes acute/grave marks but retains underdots.\n\n'
    text += '| Unaligned acoustic diagnostic (median per clip) | Original recordings | MMS synthesis |\n| --- | ---: | ---: |\n'
    for key, label in [('duration_sec', 'Duration (seconds)'), ('low_energy_fraction', 'Low-energy fraction'), ('f0_p10_p90_range_semitones', 'Within-clip pitch spread (semitones)')]:
        text += '| {} | {:.3f} | {:.3f} |\n'.format(label, ref[key]['median'], gen[key]['median'])
    text += '\nLow energy is a fixed-amplitude measurement, not VAD or an exclusion rule. Pitch spread is not tone accuracy. The voices differ and the signals are not syllable-aligned.\n\n'
    text += '{} reference recording(s) had no voiced pitch frames estimated and need manual inspection; none were automatically excluded or relabeled. All prompts remain in the scorecard.\n\n'.format(a['items'] - ref['median_f0_hz']['count'])
    text += '**Still pending:** native transcript/tone verification, calibrated Yoruba ASR, validated tone error rate, syllable-aligned normalized pitch errors, confirmed repetition/truncation judgments, and target-device memory/latency. The immediate next gate is a checked Yoruba evaluation set and a reviewed training pilot.\n\n'
    text += 'Acoustic and ASR reports are joined only after their hashes and item counts agree. Per-record audio/text/ASR results remain private. See [evaluation protocol](EVALUATION.md) for normalization and limitations.\n'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'scorecard.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (output / 'SCORECARD.md').write_text(text, encoding='utf-8')
    (output / '_SUCCESS').touch()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acoustics', type=Path, required=True)
    parser.add_argument('--asr', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.acoustics, args.asr, args.output), indent=2))
