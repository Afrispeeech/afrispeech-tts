#!/usr/bin/env python3
"""Bounded unadapted Pocket teacher baseline on English control and frozen Yoruba prompts."""
import argparse
import json
from pathlib import Path
import time

from prepare_mms_training_data import sha


def run(config, items, voice_decisions, output, max_seconds=15):
    config, items, voice_decisions, output = map(Path, (config, items, voice_decisions, output))
    import numpy as np
    import soundfile as sf
    import torch
    from pocket_tts import TTSModel
    reviews = [json.loads(line) for line in voice_decisions.read_text(encoding='utf-8').splitlines()]
    voices = [r for r in reviews if r['keep_decision'] and 'unflagged_control' in r['sampling_categories'] and 3 <= sf.info(r['audio_path']).duration <= 10]
    if not voices:
        raise ValueError('No eligible user-accepted voice prompt')
    voice = voices[0]
    if sha(voice['audio_path']) != voice['source_audio_sha256']:
        raise ValueError('Voice prompt bytes differ from the reviewed recording')
    rows = [json.loads(line) for line in items.read_text(encoding='utf-8').splitlines()]
    prompts = [{'utterance_id': 'english-control', 'text': 'This is the original speech model before Yoruba language adaptation.', 'split': 'control'}]
    prompts += [{k: row[k] for k in ('utterance_id', 'text', 'split')} for row in rows if row['split'] == 'test'][:3]
    output.mkdir(parents=True, exist_ok=False)
    model = TTSModel.load_model(config=str(config))
    torch.set_num_threads(2)
    state = model.get_state_for_audio_prompt(Path(voice['audio_path']))
    results = []
    for index, row in enumerate(prompts):
        torch.manual_seed(20261206)
        chunks, samples, capped = [], 0, False
        started = time.perf_counter()
        generator = model.generate_audio_stream(state, row['text'], copy_state=True)
        for chunk in generator:
            chunk = chunk.detach().cpu().flatten()
            room = round(max_seconds * model.sample_rate) - samples
            chunks.append(chunk[:room])
            samples += min(len(chunk), room)
            if samples >= round(max_seconds * model.sample_rate):
                capped = True
                generator.close()
                break
        elapsed = time.perf_counter() - started
        audio = torch.cat(chunks).numpy() if chunks else np.array([])
        if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError('Invalid Pocket baseline waveform')
        filename = 'baseline-' + str(index).zfill(2) + '.wav'
        sf.write(output / filename, audio, model.sample_rate, subtype='FLOAT')
        results.append(dict(row, audio_file=filename, duration_sec=len(audio) / model.sample_rate,
                            synthesis_sec=elapsed, real_time_factor=elapsed / (len(audio) / model.sample_rate),
                            capped_at_max_seconds=capped, sha256=sha(output / filename)))
    report = {'model': 'Unadapted official English 24-layer teacher', 'sample_rate': model.sample_rate,
              'voice_prompt_sha256': voice['source_audio_sha256'], 'voice_quality_review': 'accepted by project owner',
              'items_sha256': sha(items), 'config_sha256': sha(config), 'results': results,
              'yoruba_support_established': False, 'native_linguistic_review': 'pending',
              'training_performed': False, 'original_audio_modified': False}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'items', 'voice-decisions', 'output'):parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.items, args.voice_decisions, args.output), ensure_ascii=False, indent=2))
