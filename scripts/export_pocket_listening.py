"""Export matched frozen-prompt examples from the completed Yoruba pilot."""
import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import time
import zipfile

from prepare_mms_training_data import sha


def export(root):
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from pocket_tts import TTSModel

    root = Path(root)
    out = root / 'listening-export'
    out.mkdir(exist_ok=False)
    audio_dir = out / 'audio'
    audio_dir.mkdir()
    torch.set_num_threads(2)
    baseline = json.loads((root / 'baseline/report.json').read_text())
    plan = json.loads((root / 'pilot-training/plan.json').read_text())
    events = [json.loads(s) for s in (root / 'pilot-training/run/progress.jsonl').read_text().splitlines()]
    train = [e for e in events if e['type'] == 'train']
    valid = [e for e in events if e['type'] == 'valid']
    assert max(e['step'] for e in train) == 1000
    assert all(math.isfinite(v) for e in train + valid for v in e['metrics'].values())
    assert all(math.isfinite(e['grad_norm']) for e in train)
    payload = torch.load(root / 'pilot-training/run/checkpoint_00001000.pt', map_location='cpu', weights_only=True)
    assert payload['step'] == 1000
    for group in ('model', 'ema'):
        assert all(not v.is_floating_point() or torch.isfinite(v).all() for v in payload[group].values())
    del payload
    gc.collect()
    config = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    weights = root / 'pilot-training/run/model.safetensors'
    config['weights_path'] = str(weights)
    config['weights_path_without_voice_cloning'] = None
    config['flow_lm']['lookup_table']['tokenizer_path'] = str(root / 'tokenizer/tokenizer.json')
    config['replace_characters'] = {}
    cfg = root / 'pilot-training/inference-local.yaml'
    cfg.write_text(yaml.safe_dump(config))
    model = TTSModel.load_model(config=str(cfg))
    assert all(not v.is_floating_point() or torch.isfinite(v).all() for v in model.state_dict().values())
    tts_root = root.parents[1]
    decisions = [json.loads(s) for s in (tts_root / 'quality-review-decisions/2026-11-24/review-decisions.jsonl').read_text().splitlines()]
    voice = next(r for r in decisions if r['keep_decision'] and r['source_audio_sha256'] == baseline['voice_prompt_sha256'])
    assert sha(voice['audio_path']) == baseline['voice_prompt_sha256']
    state = model.get_state_for_audio_prompt(Path(voice['audio_path']))
    refs = {r['utterance_id']: r for r in map(json.loads, (tts_root / 'yoruba-native-review/2026-11-24-v1/sample/items.jsonl').read_text().splitlines())}
    results = []
    for i, row in enumerate(baseline['results']):
        before = audio_dir / ('before-' + str(i) + '.wav')
        source = root / 'baseline' / row['audio_file']
        assert sha(source) == row['sha256']
        shutil.copyfile(source, before)
        torch.manual_seed(20261206)
        chunks, total, capped = [], 0, False
        start = time.perf_counter()
        stream = model.generate_audio_stream(state, row['text'], copy_state=True)
        for chunk in stream:
            chunk = chunk.detach().cpu().flatten()
            room = 15 * model.sample_rate - total
            chunks.append(chunk[:room])
            total += min(room, len(chunk))
            if total >= 15 * model.sample_rate:
                capped = True
                stream.close()
                break
        audio = torch.cat(chunks).numpy() if chunks else np.array([])
        assert audio.size and np.isfinite(audio).all() and np.any(audio)
        after = audio_dir / ('after-' + str(i) + '.wav')
        sf.write(after, audio, model.sample_rate, subtype='PCM_16')
        item = {'id': i, 'text': row['text'], 'split': row['split'],
                'before': 'audio/' + before.name, 'after': 'audio/' + after.name,
                'before_seconds': row['duration_sec'], 'after_seconds': len(audio) / model.sample_rate,
                'capped': capped, 'synthesis_seconds': time.perf_counter() - start,
                'after_sha256': sha(after)}
        if row['split'] == 'test':
            ref = refs[row['utterance_id']]
            samples, rate = sf.read(ref['audio_path'])
            ref_path = audio_dir / ('reference-' + str(i) + '.wav')
            sf.write(ref_path, samples, rate, subtype='PCM_16')
            item['reference'] = 'audio/' + ref_path.name
            item['reference_seconds'] = len(samples) / rate
        results.append(item)
        print(json.dumps({'exported': i, 'seconds': item['after_seconds'], 'capped': capped}), flush=True)
    report = {'job': '54433377', 'steps': 1000, 'elapsed': '1h 29m 48s', 'data': plan['data'],
              'finite_metrics_and_checkpoint': True, 'inference_reload': True,
              'model_sha256': sha(weights), 'voice_prompt_sha256': baseline['voice_prompt_sha256'],
              'validation': [{'step': e['step'], 'loss': e['metrics']['loss']} for e in valid],
              'seed': 20261206, 'sample_rate': model.sample_rate, 'results': results,
              'native_review': 'pending', 'rl_enabled': False,
              'comparison': 'Same frozen prompts, voice recording, seed, default synthesis settings and CPU inference. Different tokenizers; pilot text embeddings were reset.'}
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (out / '_SUCCESS').touch()
    with zipfile.ZipFile(root / 'listening-export.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in out.rglob('*'):
            if p.is_file():archive.write(p, p.relative_to(out))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    export(parser.parse_args().root)
