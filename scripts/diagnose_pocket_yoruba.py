"""Audit actual training crops and compare pinned raw/EMA checkpoints on validation prompts."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random
import re
import sys
import time
import unicodedata
import zipfile

from prepare_mms_training_data import sha


def words(text):
    return re.findall(r'[\w\u0300-\u036f]+', unicodedata.normalize('NFC', text).casefold())


def diagnose(root, pocket):
    import numpy as np
    import soundfile as sf
    import torch
    from tokenizers import Tokenizer
    import yaml
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import split_into_best_sentences, prepare_text_prompt

    root, pocket = Path(root), Path(pocket)
    sys.path.insert(0, str(pocket))
    from training.dataloader.loader import DataLoader
    from training.dataloader.types import Entry
    torch.set_num_threads(2)
    out = root / 'diagnostics-v1'
    out.mkdir(exist_ok=False)
    audio_dir = out / 'audio'
    audio_dir.mkdir()
    plan = json.loads((root / 'pilot-training/plan.json').read_text())
    config = yaml.safe_load((root / 'pilot-training/config.yaml').read_text())
    if sha(root / 'pilot-training/config.yaml') != plan['config_sha256']:
        raise ValueError('Training configuration changed')
    manifests = {}
    for split in ('train', 'validation'):
        path = root / 'pilot-training' / (split + '.jsonl')
        if sha(path) != plan['manifest_sha256'][split]:raise ValueError('Manifest changed')
        manifests[split] = [json.loads(s) for s in path.read_text().splitlines()]
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer/tokenizer.json'))
    if sha(root / 'tokenizer/tokenizer.json') != plan['tokenizer_json_sha256']:
        raise ValueError('Tokenizer changed')
    rng = random.Random(20261207)
    counts = Counter()
    for row in manifests['train']:
        counts['rows'] += 1
        timed = [w for w in row['words'] if w.get('start') is not None and w.get('end') is not None]
        counts['zero_length_words'] += sum(w['end'] <= w['start'] for w in timed)
        counts['overlapping_adjacent_words'] += sum(a['end'] > b['start'] + 1e-6 for a, b in zip(timed, timed[1:]))
        for a, b in zip(row['words'], row['words'][1:]):
            if a.get('end') is None or b.get('start') is None:continue
            cut = (a['end'] + b['start']) / 2
            if cut >= 1 and row['duration'] - cut >= 1:
                counts['eligible_boundaries'] += 1
                counts['cuts_inside_aligned_word'] += int(cut < a['end'] - 1e-6 or cut > b['start'] + 1e-6)
                end = min(row['duration'], max(w['end'] for w in timed) + .2, cut + config['data']['max_duration_sec'])
                counts['target_end_before_last_word'] += int(end + .001 < max(w['end'] for w in timed))
    crops = []
    for i, row in enumerate(rng.sample(manifests['train'], 60)):
        loader = object.__new__(DataLoader)
        loader.rng = random.Random(20261207 + i)
        for key in ('max_duration_sec', 'max_voice_prompt_sec', 'prompt_trim_max_sec', 'final_punct_dropout'):
            setattr(loader, key, config['data'][key])
        loader.sample_rate, loader.frame_rate = 24000, 12.5
        loader.tokenize = lambda text: tokenizer.encode(text).ids
        entry = Entry(**row)
        chosen = loader._choose_cut(entry)
        if chosen is None:raise ValueError('Prepared row has no safe cut')
        loader._choose_cut = lambda entry, chosen=chosen: chosen
        audio, tokens, prompt, _ = loader._sample(entry)
        cut, text = chosen
        end = min(row['duration'], loader._last_word_end(entry) + loader.TRAIL_SEC)
        expected_samples = round(min(end-cut, loader.max_duration_sec) * 24000)
        if abs(len(audio)-expected_samples) > 48:raise ValueError('Decoded crop duration differs from loader calculation')
        decoded = tokenizer.decode(tokens.tolist())
        if words(text) != words(decoded):raise ValueError('Crop tokenization dropped or changed words')
        counts['decoded_crops'] += 1
        counts['finite_crops'] += int(np.isfinite(audio).all() and np.isfinite(prompt).all())
        if i < 6:
            prefix = 'audio/crop-' + str(i)
            sf.write(out / (prefix+'-target.wav'), audio, 24000, subtype='PCM_16')
            sf.write(out / (prefix+'-prompt.wav'), prompt, 24000, subtype='PCM_16')
            full, rate = sf.read(row['path'])
            sf.write(out / (prefix+'-full.wav'), full, rate, subtype='PCM_16')
            crops.append({'id': i, 'full_text': row['transcript'], 'target_text': text,
                          'tokenized_text': decoded, 'cut_seconds': cut, 'target_end_seconds': end,
                          'source_seconds': len(full)/rate,
                          'target_seconds': len(audio)/24000, 'prompt_seconds': len(prompt)/24000,
                          'full': prefix+'-full.wav', 'prompt': prefix+'-prompt.wav', 'target': prefix+'-target.wav'})
    (out / 'crop-audit.json').write_text(json.dumps({'counts': dict(counts), 'crops': crops,
        'scope': 'Geometry across all training rows and 60 decoded real loader samples; six exported. Not a human alignment or tone certification.'}, ensure_ascii=False, indent=2))
    print('CROP_AUDIT', json.dumps(dict(counts)), flush=True)
    ordered = sorted(manifests['validation'], key=lambda row: (len(row['transcript'].split()), row['path']))
    selected = [ordered[i] for i in (10, 35, 85, 115, 165, 190)]
    prompts = []
    for i, row in enumerate(selected):
        audio, rate = sf.read(row['path'])
        name = 'audio/dev-reference-' + str(i) + '.wav'
        sf.write(out / name, audio, rate, subtype='PCM_16')
        prompts.append({'id': i, 'text': row['transcript'], 'reference': name, 'reference_seconds': len(audio)/rate,
                        'split': 'validation-development', 'word_count': len(row['transcript'].split())})
    baseline = json.loads((root / 'baseline/report.json').read_text())
    decisions_path = root.parents[1] / 'quality-review-decisions/2026-11-24/review-decisions.jsonl'
    decisions = [json.loads(s) for s in decisions_path.read_text().splitlines()]
    voice = next(r for r in decisions if r['keep_decision'] and r['source_audio_sha256'] == baseline['voice_prompt_sha256'])
    if sha(voice['audio_path']) != baseline['voice_prompt_sha256']:raise ValueError('Voice changed')
    inference = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    inference['flow_lm']['lookup_table']['tokenizer_path'] = str(root / 'tokenizer/tokenizer.json')
    inference['replace_characters'] = {}
    cfg = out / 'inference-local.yaml'
    cfg.write_text(yaml.safe_dump(inference))
    variants, results = [], []
    for step in (800, 900, 1000):
        checkpoint = root / 'pilot-training/run' / ('checkpoint_' + str(step).zfill(8) + '.pt')
        checkpoint_hash = sha(checkpoint)
        for weight_kind in ('ema', 'raw'):
            model = TTSModel.load_model(config=cfg, checkpoint=checkpoint)
            if weight_kind == 'raw':model.load_training_checkpoint(checkpoint, use_ema=False)
            state = model.get_state_for_audio_prompt(Path(voice['audio_path']))
            thresholds = [-4.0, -2.0, -1.0] if step == 1000 else [-4.0]
            for threshold in thresholds:
                model.eos_threshold = threshold
                variant_id = str(step)+'-'+weight_kind+'-eos'+str(abs(int(threshold)))
                variants.append({'id': variant_id, 'step': step, 'weights': weight_kind, 'eos_threshold': threshold,
                                 'checkpoint_sha256': checkpoint_hash})
                for prompt in prompts:
                    chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer, prompt['text'], 50,
                        model.pad_with_spaces_for_short_inputs, remove_semicolons=model.remove_semicolons,
                        append_terminal_punctuation=model.append_terminal_punctuation,
                        capitalize_first_letter=model.capitalize_first_letter, replace_characters=model.replace_characters)
                    prepared = [prepare_text_prompt(c, model.pad_with_spaces_for_short_inputs, model.remove_semicolons,
                        model.append_terminal_punctuation, model.capitalize_first_letter, model.replace_characters)[0] for c in chunks]
                    if words(' '.join(prepared)) != words(prompt['text']):raise ValueError('Inference preprocessing changed words')
                    torch.manual_seed(20261206)
                    pieces, total, capped = [], 0, False
                    started = time.perf_counter()
                    stream = model.generate_audio_stream(state, prompt['text'], copy_state=True)
                    for piece in stream:
                        piece = piece.detach().cpu().flatten()
                        room = 20 * model.sample_rate - total
                        pieces.append(piece[:room])
                        total += min(room, len(piece))
                        if total >= 20 * model.sample_rate:
                            capped = True
                            stream.close()
                            break
                    audio = torch.cat(pieces).numpy() if pieces else np.array([])
                    if not audio.size or not np.isfinite(audio).all():raise ValueError('Invalid diagnostic waveform')
                    filename = 'audio/'+variant_id+'-prompt'+str(prompt['id'])+'.wav'
                    sf.write(out / filename, audio, model.sample_rate, subtype='PCM_16')
                    result = {'variant': variant_id, 'prompt_id': prompt['id'], 'audio': filename,
                              'seconds': len(audio)/model.sample_rate, 'capped': capped,
                              'nonzero': bool(np.any(audio)), 'synthesis_seconds': time.perf_counter()-started,
                              'prepared_chunks': prepared, 'sha256': sha(out / filename)}
                    results.append(result)
                    print(json.dumps({k: result[k] for k in ('variant','prompt_id','seconds','capped')}), flush=True)
            del state, model
            gc.collect()
    report = {'purpose': 'development diagnostics; no model-quality winner selected', 'prompts': prompts,
              'variants': variants, 'results': results, 'crop_audit': json.loads((out/'crop-audit.json').read_text()),
              'seed': 20261206, 'voice_prompt_sha256': baseline['voice_prompt_sha256'],
              'tokenizer_sha256': plan['tokenizer_json_sha256'], 'ema_decay': .999,
              'initial_ema_contribution_at_1000': .999**1000, 'linguistic_review': 'pending',
              'test_set_used_for_tuning': False, 'rl_enabled': False}
    (out/'diagnostics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (out/'_SUCCESS').touch()
    with zipfile.ZipFile(root/'diagnostics-v1.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in out.rglob('*'):
            if path.is_file() and path.suffix != '.yaml':archive.write(path, path.relative_to(out))
    print('SUCCESS', len(results), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pocket', type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.root, args.pocket)
