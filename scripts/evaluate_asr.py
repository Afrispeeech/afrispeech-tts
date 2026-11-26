#!/usr/bin/env python3
"""Independent ASR transcription of matching natural/generated evaluation audio."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from evaluate_tts import aggregate_text, score_text, sha


def evaluate(evaluation, checkpoint, output, device='cuda'):
    evaluation, checkpoint, output = map(Path, (evaluation, checkpoint, output))
    checkpoint = checkpoint.resolve(strict=True)
    if not (evaluation / '_SUCCESS').exists():
        raise ValueError('Acoustic evaluation incomplete')
    records = [json.loads(line) for line in (evaluation / 'records.jsonl').read_text(encoding='utf-8').splitlines()]
    report = json.loads((evaluation / 'report.json').read_text(encoding='utf-8'))
    if len(records) != report['items'] or len({r['utterance_id'] for r in records}) != len(records):
        raise ValueError('Invalid evaluation row accounting')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from scipy.signal import resample_poly
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable')
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(20261126)
    dtype = torch.float16 if device == 'cuda' else torch.float32
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(str(checkpoint), local_files_only=True,
                                                    torch_dtype=dtype).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    transcripts = []
    for row in records:
        entry = {'utterance_id': row['utterance_id'], 'text': row['text']}
        for kind in ('reference', 'generated'):
            path = Path(row[kind + '_path'])
            if sha(path) != row[kind + '_sha256']:
                raise ValueError('Audio changed after acoustic evaluation')
            audio, rate = sf.read(path, dtype='float64', always_2d=True)
            if audio.shape[1] != 1 or not np.isfinite(audio).all() or len(audio) / rate > 30:
                raise ValueError('ASR pilot requires finite mono clips no longer than 30 seconds')
            audio = audio[:, 0]
            divisor = math.gcd(rate, 16000)
            audio = resample_poly(audio, 16000 // divisor, rate // divisor) if rate != 16000 else audio
            features = processor(audio.astype(np.float32), sampling_rate=16000, return_tensors='pt', return_attention_mask=True)
            inputs = {key: value.to(device=device, dtype=dtype) if key == 'input_features' else value.to(device) for key, value in features.items()}
            if device == 'cuda': torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(**inputs, language='yoruba', task='transcribe',
                                     do_sample=False, num_beams=1, max_new_tokens=256, return_timestamps=False)
            if device == 'cuda': torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            hypothesis = processor.batch_decode(ids, skip_special_tokens=True)[0]
            entry[kind] = {'transcript': hypothesis, 'asr_inference_sec': elapsed,
                           'tone_preserving': score_text(row['text'], hypothesis),
                           'tone_insensitive_diagnostic': score_text(row['text'], hypothesis, True)}
        transcripts.append(entry)
        print(json.dumps({'transcribed_pairs': len(transcripts), 'total_pairs': len(records)}), flush=True)
    metrics = {kind: {policy: aggregate_text([r[kind][policy] for r in transcripts]) for policy in
                     ('tone_preserving', 'tone_insensitive_diagnostic')} for kind in ('reference', 'generated')}
    result = {'items': len(transcripts), 'asr_checkpoint': str(checkpoint), 'asr_revision_directory': checkpoint.name,
              'language': 'yoruba', 'task': 'transcribe', 'device': device,
              'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
              'evaluation_report_sha256': sha(evaluation / 'report.json'),
              'evaluation_records_sha256': sha(evaluation / 'records.jsonl'),
              'packages': {name: importlib.metadata.version(name) for name in ['torch', 'transformers', 'scipy', 'numpy', 'soundfile']},
              'generation': {'do_sample': False, 'num_beams': 1, 'max_new_tokens': 256, 'reference_text_given_to_asr': False},
              'metrics': metrics,
              'decoding_completion_assessment': 'Not inferred from returned EOS: Transformers Whisper postprocesses returned sequences. Max-token cap is recorded; truncation requires separate review.',
              'normalization': {'tone_preserving': 'NFC, casefold, punctuation replaced by whitespace, whitespace collapsed. CER counts Unicode codepoints including spaces.',
                                'tone_insensitive_diagnostic': 'Same, with only acute/grave combining marks removed; vowel underdots retained. Does not measure tone correctness.'},
              'limitations': ['Reference transcripts are not yet native-certified; these are provisional ASR-based scores.',
                              'Whisper Yoruba transcription quality is not calibrated on a separate checked set.',
                              'Natural recordings and MMS synthesis have different speakers and recording conditions.',
                              'The natural-audio score is context for ASR/transcript limitations, not a mathematical correction to TTS scores.',
                              'These CER/WER values cannot establish lexical-tone accuracy.'],
              'training_performed': False, 'original_audio_modified': False}
    (output / 'transcripts.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in transcripts), encoding='utf-8')
    (output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.evaluation, args.checkpoint, args.output, args.device), indent=2))
