#!/usr/bin/env python3
"""Measure a fixed TTS sample; acoustic diagnostics are not tone-accuracy scores."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import unicodedata

import numpy as np
import soundfile as sf


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize(text, tone_insensitive=False):
    text = unicodedata.normalize('NFC', text).casefold()
    if tone_insensitive:
        text = ''.join(c for c in unicodedata.normalize('NFD', text) if c not in '\u0300\u0301')
        text = unicodedata.normalize('NFC', text)
    text = ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in text)
    return ' '.join(text.split())


def edit_counts(reference, hypothesis):
    # Store substitution/deletion/insertion counts; ties prefer diagonal then deletion.
    previous = [(0, 0, i) for i in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, 1):
        current = [(0, i, 0)]
        for j, actual in enumerate(hypothesis, 1):
            s, d, ins = previous[j - 1]
            diagonal = (s + int(expected != actual), d, ins)
            s, d, ins = previous[j]
            deletion = (s, d + 1, ins)
            s, d, ins = current[j - 1]
            insertion = (s, d, ins + 1)
            current.append(min((diagonal, deletion, insertion), key=sum))
        previous = current
    s, d, ins = previous[-1]
    return {'substitutions': s, 'deletions': d, 'insertions': ins,
            'errors': s + d + ins, 'reference_units': len(reference),
            'rate': (s + d + ins) / len(reference) if reference else None}


def score_text(reference, hypothesis, tone_insensitive=False):
    reference, hypothesis = (normalize(t, tone_insensitive) for t in (reference, hypothesis))
    return {'cer': edit_counts(reference, hypothesis), 'wer': edit_counts(reference.split(), hypothesis.split())}


def aggregate_text(records):
    output = {}
    for metric in ('cer', 'wer'):
        totals = {key: sum(r[metric][key] for r in records) for key in
                  ('substitutions', 'deletions', 'insertions', 'errors', 'reference_units')}
        totals['rate'] = totals['errors'] / totals['reference_units'] if totals['reference_units'] else None
        output[metric] = totals
    return output


def energy_metrics(audio, rate):
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or rate < 1:
        raise ValueError('Invalid mono waveform')
    magnitude = np.abs(audio)
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    width = max(1, round(rate * 0.02))
    levels = np.array([np.sqrt(np.mean(audio[i:i + width].astype(np.float64) ** 2)) for i in range(0, len(audio), width)])
    quiet = levels <= 0.01
    bounds = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    intervals = [(a * width / rate, min(b * width, len(audio)) / rate) for a, b in zip(bounds[::2], bounds[1::2])]
    duration = len(audio) / rate
    internal = [(a, b) for a, b in intervals if a > 0 and b < duration and b - a >= 0.2]
    return {'duration_sec': duration, 'sample_rate': rate, 'peak': float(magnitude.max()),
            'rms_dbfs': 20 * math.log10(rms) if rms else None,
            'all_zero': not bool(np.any(audio)),
            'near_full_scale_fraction': float(np.mean(magnitude >= 0.999)),
            'over_full_scale_fraction': float(np.mean(magnitude > 1)),
            'low_energy_fraction': sum(b - a for a, b in intervals) / duration,
            'leading_low_energy_sec': intervals[0][1] if intervals and intervals[0][0] == 0 else 0,
            'trailing_low_energy_sec': duration - intervals[-1][0] if intervals and intervals[-1][1] == duration else 0,
            'internal_low_energy_intervals_ge_0_2s': len(internal)}


def pitch_metrics(audio, rate):
    import librosa
    from scipy.signal import resample_poly
    target = 16000
    divisor = math.gcd(rate, target)
    audio = resample_poly(audio, target // divisor, rate // divisor) if rate != target else audio
    f0, voiced, probability = librosa.pyin(audio.astype(np.float64), sr=target, fmin=50, fmax=600,
                                         frame_length=1024, hop_length=160, center=True)
    valid = voiced & np.isfinite(f0)
    values = f0[valid]
    result = {'voiced_frame_fraction': float(np.mean(valid)), 'voiced_frames': int(np.sum(valid)),
              'median_f0_hz': None, 'f0_p10_hz': None, 'f0_p90_hz': None,
              'f0_p10_p90_range_semitones': None}
    if len(values):
        p10, median, p90 = np.percentile(values, [10, 50, 90])
        result.update(median_f0_hz=float(median), f0_p10_hz=float(p10), f0_p90_hz=float(p90),
                      f0_p10_p90_range_semitones=float(12 * np.log2(p90 / p10)))
    return result, f0, valid


def describe(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {'count': 0, 'mean': None, 'median': None, 'p90': None}
    return {'count': len(values), 'mean': float(np.mean(values)),
            'median': float(np.median(values)), 'p90': float(np.percentile(values, 90))}


def evaluate(baseline, items, output, allowed_audio_root):
    baseline, items, output = map(Path, (baseline, items, output))
    root = Path(allowed_audio_root).resolve(strict=True)
    if not (baseline / '_SUCCESS').is_file():
        raise ValueError('Incomplete synthesis run')
    source = json.loads((baseline / 'report.json').read_text(encoding='utf-8'))
    if source['items_sha256'] != sha(items):
        raise ValueError('Synthesis prompt file differs from evaluation file')
    sample_rows = [json.loads(line) for line in items.read_text(encoding='utf-8').splitlines()]
    sample = {row['utterance_id']: row for row in sample_rows}
    results = source['results']
    if len(sample) != len(sample_rows) or len({r['utterance_id'] for r in results}) != len(results):
        raise ValueError('Duplicate prompt IDs')
    if len(results) != source['generated_items'] or not results:
        raise ValueError('Invalid synthesis accounting')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'pitch-tracks').mkdir()
    measured = []
    for i, result in enumerate(results):
        row = sample[result['utterance_id']]
        if any(row[k] != result[k] for k in ('text', 'split')) or row['split'] != 'test':
            raise ValueError('Prompt mismatch or non-test sample')
        reference = Path(row['audio_path']).resolve(strict=True)
        reference.relative_to(root)
        generated = (baseline / result['audio_file']).resolve(strict=True)
        generated.relative_to(baseline.resolve(strict=True))
        record = {'utterance_id': row['utterance_id'], 'split': row['split'], 'speaker_id': row['speaker_id'],
                  'text': row['text'], 'reference_path': str(reference), 'generated_path': str(generated),
                  'reference_sha256': sha(reference), 'generated_sha256': sha(generated)}
        tracks = {}
        for kind, path in (('reference', reference), ('generated', generated)):
            audio, rate = sf.read(path, dtype='float64', always_2d=True)
            if audio.shape[1] != 1:
                raise ValueError('Expected mono audio')
            audio = audio[:, 0]
            metrics = energy_metrics(audio, rate)
            pitch, f0, voiced = pitch_metrics(audio, rate)
            record[kind] = dict(metrics, **pitch)
            tracks[kind + '_f0'] = f0
            tracks[kind + '_voiced'] = voiced
        np.savez_compressed(output / 'pitch-tracks' / ('item-' + str(i).zfill(3) + '.npz'), **tracks)
        record['duration_ratio_generated_to_reference'] = record['generated']['duration_sec'] / record['reference']['duration_sec']
        measured.append(record)
        print(json.dumps({'measured': len(measured), 'total': len(results)}), flush=True)
    sides = {}
    for kind in ('reference', 'generated'):
        sides[kind] = {metric: describe([r[kind][metric] for r in measured]) for metric in
                       ('duration_sec', 'low_energy_fraction', 'leading_low_energy_sec', 'trailing_low_energy_sec',
                        'internal_low_energy_intervals_ge_0_2s', 'near_full_scale_fraction', 'median_f0_hz',
                        'f0_p10_p90_range_semitones', 'voiced_frame_fraction')}
        sides[kind]['all_zero_files'] = sum(r[kind]['all_zero'] for r in measured)
        sides[kind]['files_with_over_full_scale_samples'] = sum(r[kind]['over_full_scale_fraction'] > 0 for r in measured)
    report = {'items': len(measured), 'unique_reference_speakers': len({r['speaker_id'] for r in measured}),
              'split': 'test', 'scope': 'fixed 30-speaker diagnostic pilot; references not linguistically certified',
              'baseline_report_sha256': sha(baseline / 'report.json'), 'items_sha256': sha(items),
              'checkpoint_revision': source['checkpoint_revision_directory'], 'seed': source['seed'],
              'tts_device': source['device'], 'tts_threads': source['threads'], 'synthesis_packages': source['packages'],
              'packages': {name: importlib.metadata.version(name) for name in ['numpy', 'soundfile', 'librosa', 'scipy']},
              'hardware': {'hostname': platform.node(), 'processor': platform.processor()},
              'real_time_factor': describe([r['real_time_factor'] for r in results]),
              'aggregate_real_time_factor': sum(r['inference_sec'] for r in results) / sum(r['duration_sec'] for r in results),
              'synthesis_total_inference_sec': sum(r['inference_sec'] for r in results),
              'generated_total_duration_sec': sum(r['duration_sec'] for r in results),
              'completed_synthesis_items': len(results), 'unknown_token_total': sum(r['unknown_tokens'] for r in results),
              'duration_ratio_generated_to_reference': describe([r['duration_ratio_generated_to_reference'] for r in measured]),
              'acoustic_diagnostics': sides,
              'pending_metrics': ['ASR CER/WER', 'validated tone error rate', 'syllable-aligned normalized F0 error/correlation', 'aligned pause/duration errors', 'repetition/truncation judgments', 'target-device memory and latency'],
              'method': {'pitch': 'librosa.pyin; 16k analysis copies, fmin=50Hz, fmax=600Hz, frame=1024, hop=160, center=True',
                         'low_energy': '20ms RMS <= -40dBFS; amplitude proxy, not VAD or a silence-rejection rule',
                         'timing': 'CPU model-forward wall time; excludes loading/tokenization/I/O, includes first inference; not end-to-end latency',
                         'pitch_comparison': 'Unaligned within-utterance pitch ranges only. No raw cross-speaker F0 error or automatic H/M/L labels.'},
              'original_audio_modified': False, 'training_performed': False}
    (output / 'records.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in measured), encoding='utf-8')
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--items', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allowed-audio-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.baseline, args.items, args.output, args.allowed_audio_root), indent=2))
