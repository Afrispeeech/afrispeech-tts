"""Matched 11k control/paced development inference with frozen 10k EMA references."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
from prepare_mms_training_data import sha

PACK = 'pacing-training-review-v1'
IDS = [0, 2, 10, 22, 20, 11, 12, 21]
SEEDS = [20261206, 20261207, 20261208]
WEIGHTS = ['ema', 'raw']
MODES = ['automatic', 'sentences']
ARMS = ['control', 'paced']


def prepare(root):
    root = Path(root)
    source = root / 'long-text-validation-v1'
    old = json.loads((source / 'report.json').read_text())
    if sha(source / 'metadata.json') != old['metadata_sha256']:
        raise ValueError('Historical pack changed')
    out = root / PACK
    out.mkdir(exist_ok=False)
    (out / 'audio').mkdir()
    inputs = [next(i for i in old['inputs'] if i['id'] == ident) for ident in IDS]
    models = {}
    for arm in ARMS:
        directory = root / 'pacing-training-v1' / arm
        if json.loads((directory / 'training-exit.json').read_text())['exit_code'] != 0:
            raise ValueError('Training arm did not finish')
        events = [json.loads(s) for s in (directory / 'run/progress.jsonl').read_text().splitlines()]
        if max(e['step'] for e in events if e['type'] == 'train') != 11000:
            raise ValueError('Training did not reach 11000')
        checkpoint = directory / 'run/checkpoint_00011000.pt'
        models[arm] = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
                       'plan_sha256': sha(directory / 'plan.json')}
    baselines = []
    for item in inputs:
        if sha(source / item['reference']) != item['reference_sha256']:
            raise ValueError('Reference changed')
        shutil.copyfile(source / item['reference'], out / item['reference'])
        for seed in SEEDS:
            for mode in MODES:
                row = next(r for r in old['results'] if r['input_id'] == item['id'] and r['seed'] == seed and r['mode'] == mode)
                if sha(source / row['audio']) != row['sha256']:
                    raise ValueError('Historical baseline changed')
                shutil.copyfile(source / row['audio'], out / row['audio'])
                baselines.append(dict(row, step=10000, weights='ema', historical=True))
    d = {'pack_id': PACK, 'inputs': inputs, 'seeds': SEEDS, 'weights': WEIGHTS, 'modes': MODES, 'arms': ARMS,
         'models': models, 'baselines': baselines, 'source_pack_id': old['pack_id'],
         'source_metadata_sha256': old['metadata_sha256'], 'baseline_checkpoint_sha256': old['checkpoint_sha256'],
         'voice_prompt_sha256': old['voice_prompt_sha256'], 'tokenizer_sha256': old['tokenizer_sha256'],
         'teacher_config_sha256': sha(root / 'teacher-local.yaml'), 'eos_threshold': -4.0, 'duration_cap_seconds': 90,
         'step': 11000, 'final_test_used': False, 'quality_accepted': False,
         'design': 'Matched 11k control vs paced arms at identical seed, text, voice, mode and weight type. Historical 10k baseline is EMA only, explicitly not a matched RAW baseline. No pause edits or time stretching.'}
    (out / 'metadata.json').write_text(json.dumps(d, ensure_ascii=False, indent=2))
    (out / 'metadata.sha256').write_text(sha(out / 'metadata.json'))
    print(json.dumps({'inputs': len(inputs), 'new_outputs': 192, 'historical_outputs': len(baselines)}), flush=True)


def generate(root, shard):
    import numpy as np
    import soundfile as sf
    import threading
    import torch
    import yaml
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import split_into_best_sentences, prepare_text_prompt
    from diagnose_pocket_yoruba import words
    root = Path(root)
    out = root / PACK
    d = json.loads((out / 'metadata.json').read_text())
    if sha(out / 'metadata.json') != (out / 'metadata.sha256').read_text():
        raise ValueError('Metadata changed')
    arm, kind, seed = ARMS[shard // 6], WEIGHTS[(shard // 3) % 2], SEEDS[shard % 3]
    checkpoint = Path(d['models'][arm]['checkpoint'])
    if sha(checkpoint) != d['models'][arm]['checkpoint_sha256'] or sha(root / 'teacher-local.yaml') != d['teacher_config_sha256']:
        raise ValueError('Model assets changed')
    token = root / 'tokenizer/tokenizer.json'
    if sha(token) != d['tokenizer_sha256']:
        raise ValueError('Tokenizer changed')
    cfg = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    cfg['flow_lm']['lookup_table']['tokenizer_path'] = str(token)
    cfg['replace_characters'] = {}
    path = out / ('inference-' + str(shard) + '.yaml')
    path.write_text(yaml.safe_dump(cfg))
    torch.set_num_threads(2)
    model = TTSModel.load_model(config=path, checkpoint=checkpoint)
    if kind == 'raw':
        model.load_training_checkpoint(checkpoint, use_ema=False)
    model.eos_threshold = -4.0
    decisions = [json.loads(s) for s in (root.parents[1] / 'quality-review-decisions/2026-11-24/review-decisions.jsonl').read_text().splitlines()]
    voice = next(v for v in decisions if v['keep_decision'] and v['source_audio_sha256'] == d['voice_prompt_sha256'])
    if sha(voice['audio_path']) != d['voice_prompt_sha256']:
        raise ValueError('Voice changed')
    state = model.get_state_for_audio_prompt(Path(voice['audio_path']))
    results = []
    for item in d['inputs']:
        for mode in MODES:
            texts = item['sentence_parts'] if mode == 'sentences' else [item['text']]
            maximum = 10000 if mode == 'sentences' else 50
            prepared = []
            for text in texts:
                chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer, text, maximum,
                    model.pad_with_spaces_for_short_inputs, remove_semicolons=model.remove_semicolons,
                    append_terminal_punctuation=model.append_terminal_punctuation,
                    capitalize_first_letter=model.capitalize_first_letter, replace_characters=model.replace_characters)
                prepared.extend(prepare_text_prompt(c, model.pad_with_spaces_for_short_inputs, model.remove_semicolons,
                    model.append_terminal_punctuation, model.capitalize_first_letter, model.replace_characters)[0] for c in chunks)
            if words(' '.join(prepared)) != words(item['text']):
                raise ValueError('Inference changed written words or tone marks')
            torch.manual_seed(seed)
            stop = threading.Event()
            parts, total, capped = [], 0, False
            for text in texts:
                stream = model.generate_audio_stream(state, text, max_tokens=maximum, copy_state=True, stop=stop)
                for part in stream:
                    part = part.detach().cpu().flatten()
                    room = 90 * model.sample_rate - total
                    parts.append(part[:room])
                    total += min(room, len(part))
                    if total >= 90 * model.sample_rate:
                        capped = True
                        stop.set()
                        stream.close()
                        break
                if capped:
                    break
            audio = torch.cat(parts).numpy() if parts else np.array([])
            if not len(audio) or not np.isfinite(audio).all() or not np.any(audio):
                raise ValueError('Invalid waveform')
            filename = 'audio/' + '-'.join([arm, kind, str(item['id']), str(seed), mode]) + '.wav'
            sf.write(out / filename, audio, model.sample_rate, subtype='PCM_16')
            row = {'input_id': item['id'], 'seed': seed, 'weights': kind, 'mode': mode, 'arm': arm,
                   'step': 11000, 'audio': filename, 'seconds': len(audio) / model.sample_rate, 'capped': capped,
                   'prepared_chunks': prepared, 'chunk_count': len(prepared), 'sha256': sha(out / filename),
                   'float_peak': float(np.max(np.abs(audio))), 'samples_over_pcm16_range': int(np.sum(np.abs(audio) > 1))}
            results.append(row)
            print(json.dumps({k: row[k] for k in ['input_id', 'seed', 'weights', 'mode', 'arm', 'seconds', 'capped']}), flush=True)
    (out / ('results-' + str(shard) + '.json')).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (out / ('_SUCCESS-' + str(shard))).touch()


def collect(root):
    root = Path(root)
    out = root / PACK
    d = json.loads((out / 'metadata.json').read_text())
    if sha(out / 'metadata.json') != (out / 'metadata.sha256').read_text():
        raise ValueError('Metadata changed')
    results = []
    for shard in range(12):
        if not (out / ('_SUCCESS-' + str(shard))).exists():
            raise ValueError('Incomplete generation shard')
        results.extend(json.loads((out / ('results-' + str(shard) + '.json')).read_text()))
    expected = {(i['id'], s, w, m, a) for i in d['inputs'] for s in SEEDS for w in WEIGHTS for m in MODES for a in ARMS}
    if len(results) != len(expected) or {(r['input_id'], r['seed'], r['weights'], r['mode'], r['arm']) for r in results} != expected:
        raise ValueError('Condition coverage mismatch')
    for row in results + d['baselines']:
        if sha(out / row['audio']) != row['sha256']:
            raise ValueError('Audio changed')
    report = dict(d, metadata_sha256=sha(out / 'metadata.json'), results=results, human_review_pending=True)
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    files = {'report.json', 'metadata.json'} | {r['audio'] for r in results + d['baselines']} | {i['reference'] for i in d['inputs']}
    with zipfile.ZipFile(root / (PACK + '.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.write(out / name, name)
    (out / '_SUCCESS').touch()
    print(json.dumps({'new_outputs': len(results), 'caps': sum(r['capped'] for r in results)}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--mode', choices=['prepare', 'generate', 'collect'], required=True)
    p.add_argument('--shard', type=int, choices=range(12))
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare(a.root)
    elif a.mode == 'collect':
        collect(a.root)
    else:
        if a.shard is None:
            p.error('--shard required')
        generate(a.root, a.shard)
