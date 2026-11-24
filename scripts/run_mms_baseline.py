#!/usr/bin/env python3
"""Generate an offline, unmodified MMS reference baseline; no training or source edits."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time


def run(checkpoint, items, output, split='test', limit=3, threads=2, seed=20261124):
    if limit < 1 or threads < 1:
        raise ValueError('Limit and thread count must be positive')
    checkpoint, items, output = map(Path, (checkpoint, items, output))
    checkpoint = checkpoint.resolve(strict=True)
    rows = [json.loads(line) for line in items.read_text(encoding='utf-8').splitlines()]
    rows = [row for row in rows if row['split'] == split][:limit]
    if not rows:
        raise ValueError('No sample items match the requested split')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import VitsModel, VitsTokenizer

    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    tokenizer = VitsTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    model = VitsModel.from_pretrained(str(checkpoint), local_files_only=True).to('cpu').eval()
    sample_rate = model.config.sampling_rate
    probes = {text: tokenizer(text)['input_ids'] for text in ['owó', 'òwò', 'owò']}
    results = []
    for index, row in enumerate(rows):
        inputs = tokenizer(row['text'], return_tensors='pt')
        started = time.perf_counter()
        with torch.inference_mode():
            waveform = model(**inputs).waveform.squeeze().cpu().numpy()
        elapsed = time.perf_counter() - started
        if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all() or not np.any(waveform):
            raise ValueError('Invalid synthesized waveform')
        filename = 'mms-yor-' + str(index + 1).zfill(3) + '.wav'
        sf.write(str(output / filename), waveform, sample_rate, subtype='FLOAT')
        result = {'utterance_id': row['utterance_id'], 'split': split, 'text': row['text'],
                  'audio_file': filename, 'sampling_rate': sample_rate,
                  'duration_sec': len(waveform) / sample_rate, 'inference_sec': elapsed,
                  'real_time_factor': elapsed / (len(waveform) / sample_rate),
                  'unknown_tokens': int((inputs['input_ids'] == tokenizer.unk_token_id).sum()),
                  'peak': float(np.max(np.abs(waveform))),
                  'input_ids': inputs['input_ids'][0].tolist(),
                  'decoded_tokens': tokenizer.convert_ids_to_tokens(inputs['input_ids'][0].tolist()),
                  'linguistic_review': 'pending', 'model_adaptation': 'none'}
        results.append(result)
    report = {'checkpoint': str(checkpoint), 'checkpoint_revision_directory': checkpoint.name,
              'items_sha256': hashlib.sha256(items.read_bytes()).hexdigest(),
              'packages': {name: importlib.metadata.version(name) for name in ['torch', 'transformers', 'numpy', 'soundfile']},
              'seed': seed, 'device': 'cpu', 'threads': threads, 'sampling_rate': sample_rate,
              'generated_items': len(results), 'orthography_probe_token_ids': probes,
              'orthography_probe_all_distinct': len({tuple(ids) for ids in probes.values()}) == len(probes),
              'probe_scope': 'Token-ID diagnostic only; these strings are not a validated semantic benchmark.',
              'original_audio_modified': False, 'training_performed': False,
              'quality_status': 'awaiting listening and native linguistic review', 'results': results}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--items', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'validation', 'test'], default='test')
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.items, args.output, args.split, args.limit, args.threads), ensure_ascii=False, indent=2))
