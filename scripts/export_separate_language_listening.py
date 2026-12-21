"""Matched validation-only RAW/EMA listening pack for independent Igbo and Hausa pilots."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import threading
import zipfile
from prepare_mms_training_data import sha

PACK = 'raw-ema-listening-v1'
LANGUAGES = ['igbo', 'hausa']
WEIGHTS = ['raw', 'ema']
SEEDS = [20261206, 20261207, 20261208]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, obj): Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare(stage):
    import soundfile as sf
    import numpy as np
    stage = Path(stage)
    out = stage / PACK
    out.mkdir(exist_ok=False)
    (out / 'audio').mkdir()
    models, inputs, voices = {}, [], {}
    for lang in LANGUAGES:
        root = stage / lang
        plan = read(root / 'pilot-training/plan.json')
        verified = read(root / 'pilot-training/verification.json')
        checkpoint = root / 'pilot-training/run/checkpoint_00001000.pt'
        token = root / 'tokenizer/tokenizer.json'
        manifest = root / 'pilot-training/validation.jsonl'
        if not (root / 'pilot-training/_VERIFIED').is_file() or verified['step'] != 1000 or read(root / 'pilot-training/training-exit.json')['exit_code'] != 0:
            raise ValueError('Pilot did not pass final verification')
        if sha(checkpoint) != verified['checkpoint_sha256'] or sha(token) != plan['tokenizer_json_sha256'] or sha(manifest) != plan['manifest_sha256']['validation']:
            raise ValueError('Checkpoint, tokenizer, or validation manifest changed')
        if sha(root / 'teacher-local.yaml') != plan['teacher_config_sha256']:
            raise ValueError('Teacher configuration changed')
        models[lang] = {'step': 1000, 'checkpoint_sha256': sha(checkpoint), 'tokenizer_sha256': sha(token),
                        'teacher_config_sha256': sha(root / 'teacher-local.yaml'), 'plan_sha256': sha(root / 'pilot-training/plan.json'),
                        'validation_manifest_sha256': sha(manifest), 'training_data': plan['data']}
        rows = sorted([json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()],
                      key=lambda r: (len(r['transcript'].split()), r['path']))
        chosen = [rows[round((len(rows)-1)*q)] for q in [.04, .18, .32, .46, .60, .74, .88, 1.0]]
        if len({r['path'] for r in chosen}) != 8: raise ValueError('Repeated listening selection')
        voice = next(r for r in sorted(rows, key=lambda r: hashlib.sha256(r['path'].encode()).hexdigest())
                     if 3 <= r['duration'] <= 5 and r['path'] not in {x['path'] for x in chosen})
        def reference(row, name):
            samples, rate = sf.read(row['path'], dtype='float32')
            subtype = sf.info(row['path']).subtype
            subtype = subtype if subtype in ['PCM_16', 'PCM_24', 'PCM_32'] else 'FLOAT'
            dest = out / 'audio' / name
            sf.write(dest, samples, rate, subtype=subtype)
            back, check_rate = sf.read(dest, dtype='float32')
            if rate != check_rate or not np.array_equal(samples, back): raise ValueError('Reference export changed samples')
            return {'audio': 'audio/' + name, 'sha256': sha(dest), 'source_sha256': sha(row['path']),
                    'seconds': len(samples) / rate, 'sample_rate': rate}
        voices[lang] = dict(reference(voice, lang + '-voice.wav'), text=voice['transcript'], split='validation',
                            source_path=voice['path'], relation='Same voice prompt for every RAW/EMA pair; separate from the eight text references')
        for i, row in enumerate(chosen):
            inputs.append(dict(reference(row, lang + '-reference-' + str(i) + '.wav'), id=lang+'-'+str(i),
                               language=lang, text=row['transcript'], word_count=len(row['transcript'].split()),
                               split='validation-development', selection='Frozen length-stratified natural utterance; no composite passage'))
    d = {'pack_id': PACK, 'step': 1000, 'languages': LANGUAGES, 'weights': WEIGHTS, 'seeds': SEEDS,
         'inputs': inputs, 'voices': voices, 'models': models, 'eos_threshold': -4.0,
         'duration_cap_seconds': 30, 'generation_mode': 'B automatic chunking at 50 tokens',
         'quality_accepted': False, 'final_test_used': False, 'source_audio_modified': False,
         'design': 'Each RAW/EMA pair has identical text, native voice prompt, seed, tokenizer and inference settings. Human references preserve decoded source samples. Generated audio is PCM16 with no rate, pitch, pause or denoising edits.'}
    write(out / 'private-metadata.json', d)
    (out / 'private-metadata.sha256').write_text(sha(out / 'private-metadata.json'))
    print(json.dumps({'texts': len(inputs), 'outputs': len(inputs)*len(SEEDS)*len(WEIGHTS)}), flush=True)


def generate(stage, shard, pack=PACK, training_dir='pilot-training'):
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import split_into_best_sentences, prepare_text_prompt
    from diagnose_pocket_yoruba import words
    stage = Path(stage); out = stage / pack
    if sha(out / 'private-metadata.json') != (out / 'private-metadata.sha256').read_text(): raise ValueError('Metadata changed')
    d = read(out / 'private-metadata.json')
    lang, kind, seed = LANGUAGES[shard // 6], WEIGHTS[(shard // 3) % 2], SEEDS[shard % 3]
    root = stage / lang; checkpoint = root / training_dir / 'run' / ('checkpoint_%08d.pt' % d['step'])
    for path, expected in [(checkpoint, d['models'][lang]['checkpoint_sha256']),
                           (root / 'tokenizer/tokenizer.json', d['models'][lang]['tokenizer_sha256']),
                           (root / 'teacher-local.yaml', d['models'][lang]['teacher_config_sha256'])]:
        if sha(path) != expected: raise ValueError('Inference asset changed')
    voice = d['voices'][lang]
    if sha(voice['source_path']) != voice['source_sha256']: raise ValueError('Voice prompt changed')
    cfg = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    cfg['flow_lm']['lookup_table']['tokenizer_path'] = str(root / 'tokenizer/tokenizer.json')
    cfg['replace_characters'] = {}
    config = out / ('inference-' + str(shard) + '.yaml'); config.write_text(yaml.safe_dump(cfg))
    torch.set_num_threads(2)
    model = TTSModel.load_model(config=config, checkpoint=checkpoint)
    # Explicitly select both kinds rather than relying on a load default.
    model.load_training_checkpoint(checkpoint, use_ema=kind == 'ema')
    model.eos_threshold = d['eos_threshold']
    state = model.get_state_for_audio_prompt(Path(voice['source_path']))
    results = []
    for item in [i for i in d['inputs'] if i['language'] == lang]:
        chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer, item['text'], 50,
            model.pad_with_spaces_for_short_inputs, remove_semicolons=model.remove_semicolons,
            append_terminal_punctuation=model.append_terminal_punctuation,
            capitalize_first_letter=model.capitalize_first_letter, replace_characters=model.replace_characters)
        prepared = [prepare_text_prompt(c, model.pad_with_spaces_for_short_inputs, model.remove_semicolons,
            model.append_terminal_punctuation, model.capitalize_first_letter, model.replace_characters)[0] for c in chunks]
        if words(' '.join(prepared)) != words(item['text']): raise ValueError('Inference preprocessing changed words or tones')
        torch.manual_seed(seed)
        stop = threading.Event(); parts = []; total = 0; capped = False
        stream = model.generate_audio_stream(state, item['text'], max_tokens=50, copy_state=True, stop=stop)
        for part in stream:
            part = part.detach().cpu().flatten(); room = d['duration_cap_seconds'] * model.sample_rate - total
            parts.append(part[:room]); total += min(room, len(part))
            if total >= d['duration_cap_seconds'] * model.sample_rate:
                capped = True; stop.set(); stream.close(); break
        audio = torch.cat(parts).numpy() if parts else np.array([])
        if not len(audio) or not np.isfinite(audio).all() or not np.any(audio): raise ValueError('Invalid generated waveform')
        name = 'audio/'+item['id']+'-'+kind+'-'+str(seed)+'.wav'
        sf.write(out / name, audio, model.sample_rate, subtype='PCM_16')
        row = {'input_id': item['id'], 'language': lang, 'weights': kind, 'seed': seed, 'step': d['step'],
               'audio': name, 'sha256': sha(out / name), 'seconds': len(audio)/model.sample_rate,
               'sample_rate': model.sample_rate, 'capped': capped, 'prepared_chunks': prepared,
               'float_peak': float(np.max(np.abs(audio))), 'samples_over_pcm16_range': int(np.sum(np.abs(audio)>1))}
        results.append(row); print(json.dumps({k:row[k] for k in ['input_id','weights','seed','seconds','capped']}), flush=True)
    write(out / ('results-'+str(shard)+'.json'), results)
    (out / ('_SUCCESS-'+str(shard))).touch()
    del model, state; gc.collect()


def collect(stage, pack=PACK):
    import soundfile as sf
    import numpy as np
    stage = Path(stage); out = stage / pack; d = read(out / 'private-metadata.json')
    if sha(out / 'private-metadata.json') != (out / 'private-metadata.sha256').read_text(): raise ValueError('Metadata changed')
    results = []
    for i in range(12):
        if not (out / ('_SUCCESS-'+str(i))).is_file(): raise ValueError('Generation incomplete')
        results.extend(read(out / ('results-'+str(i)+'.json')))
    expected = {(i['id'],w,s) for i in d['inputs'] for w in WEIGHTS for s in SEEDS}
    if len(results) != len(expected) or {(r['input_id'],r['weights'],r['seed']) for r in results} != expected:
        raise ValueError('Pair coverage mismatch')
    for row in results + d['inputs'] + list(d['voices'].values()) + d.get('baselines', []):
        if sha(out / row['audio']) != row['sha256']: raise ValueError('Audio hash mismatch')
        audio, rate = sf.read(out / row['audio'], dtype='float32')
        if not len(audio) or not np.isfinite(audio).all() or not np.any(audio) or rate != row['sample_rate']:
            raise ValueError('Corrupt or silent exported audio')
    d['voices'] = {lang: {k:v for k,v in voice.items() if k != 'source_path'} for lang,voice in d['voices'].items()}
    write(out / 'metadata.json', d)
    report = dict(d, metadata_sha256=sha(out / 'metadata.json'), results=results, human_review_pending=True,
                  generated_outputs=len(results), duration_caps=sum(r['capped'] for r in results))
    write(out / 'report.json', report)
    files = {'report.json','metadata.json'} | {r['audio'] for r in results+d['inputs']+list(d['voices'].values())+d.get('baselines',[])}
    with zipfile.ZipFile(stage / (pack+'.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files): z.write(out / name, name)
    (out / '_SUCCESS').touch()
    print(json.dumps({'outputs':len(results),'caps':report['duration_caps'],'metadata_sha256':report['metadata_sha256']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', type=Path, required=True); p.add_argument('--mode', choices=['prepare','generate','collect'], required=True)
    p.add_argument('--shard', type=int, choices=range(12))
    a = p.parse_args()
    if a.mode == 'prepare': prepare(a.stage)
    elif a.mode == 'collect': collect(a.stage)
    else:
        if a.shard is None: p.error('--shard is required for generation')
        generate(a.stage,a.shard)
