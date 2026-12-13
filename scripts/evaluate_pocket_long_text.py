"""Development-only long-text evaluation; never changes model or source manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from diagnose_pocket_yoruba import words
from pocket_inference_text import normalize_inference_text
from prepare_mms_training_data import sha

PACK = 'long-text-validation-v1'
SEEDS = [20261206, 20261207, 20261208]
MODES = ['whole', 'automatic', 'sentences']


def sentence_parts(text):
    parts = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if words(' '.join(parts)) != words(text):
        raise ValueError('Sentence splitting changed words')
    return parts


def compose(rows):
    """Join independent validation utterances, retaining explicit provenance."""
    text = ' '.join(r['text'].strip() + ('' if r['text'].strip()[-1] in '.!?' else '.') for r in rows)
    if words(text) != words(' '.join(r['text'] for r in rows)):
        raise ValueError('Composition changed lexical content')
    return text


def prepare(root):
    import numpy as np
    import soundfile as sf
    root = Path(root)
    source = root.parents[1] / 'yoruba-candidates/2026-11-24-user-review-v1'
    manifest = source / 'manifests/validation.jsonl'
    expected = json.loads((source / 'report.json').read_text())['splits']['validation']['sha256']
    if sha(manifest) != expected:
        raise ValueError('Validation source changed')
    prior = json.loads((root / 'punctuation-validation-v2/metadata.json').read_text())
    excluded = {tuple(words(i['source_text'])) for i in prior['inputs']}
    rows = [json.loads(s) for s in manifest.read_text().splitlines()]
    eligible = [r for r in rows if r['split'] == 'validation' and not r.get('quality_review_flags')
                and tuple(words(r['text'])) not in excluded and 0 < r['duration_sec'] <= 25]
    eligible.sort(key=lambda r: hashlib.sha256(('long-v1:' + r['utterance_id']).encode()).hexdigest())
    seen = set()
    unique = []
    for row in eligible:
        key = tuple(words(row['text']))
        if key not in seen:
            unique.append(row)
            seen.add(key)
    natural = [r for r in unique if 20 <= len(r['text'].split()) <= 30][:10]
    if len(natural) != 10:
        raise ValueError('Need ten natural 20-30 word validation utterances')
    used = {r['utterance_id'] for r in natural}
    pool = iter(r for r in unique if r['utterance_id'] not in used and 8 <= len(r['text'].split()) <= 19)
    groups = [('20-30', [r]) for r in natural]
    for label, low, high in [('31-50', 31, 50), ('51-80', 51, 80)]:
        for _ in range(10):
            selected = []
            while len(compose(selected).split()) < low:
                selected.append(next(pool))
            if len(compose(selected).split()) > high:
                raise ValueError('Composite outside declared length band')
            groups.append((label, selected))
    output = root / PACK
    output.mkdir(exist_ok=False)
    (output / 'audio').mkdir()
    inputs, lineage = [], []
    for index, (band, selected) in enumerate(groups):
        source_text = selected[0]['text'] if len(selected) == 1 else compose(selected)
        text, edits = normalize_inference_text(source_text, 'reviewed_period')
        if words(text) != words(source_text):
            raise ValueError('Repair changed words')
        parts = sentence_parts(text)
        pieces, rate = [], None
        for row in selected:
            waveform, sr = sf.read(row['audio_path'], dtype='float32', always_2d=True)
            if rate is not None and sr != rate:
                raise ValueError('Reference sample rates differ')
            rate = sr
            if pieces:
                pieces.append(np.zeros((int(.25 * sr), waveform.shape[1]), dtype='float32'))
            pieces.append(waveform)
        reference = 'audio/reference-' + str(index) + '.wav'
        sf.write(output / reference, np.concatenate(pieces), rate, subtype='PCM_16')
        inputs.append({'id': index, 'band': band, 'text': text, 'source_text': source_text,
                       'word_count': len(text.split()), 'sentence_parts': parts, 'repair_edits': edits,
                       'source_type': 'natural validation utterance' if len(selected) == 1 else 'composite of independent validation utterances',
                       'component_count': len(selected), 'reference': reference,
                       'reference_type': 'natural' if len(selected) == 1 else 'concatenated recordings with 250ms gaps; not a natural continuous passage',
                       'reference_sha256': sha(output / reference)})
        lineage.append({'id': index, 'rows': selected})
    checkpoint = root / 'continuation-10000/run/checkpoint_00010000.pt'
    if sha(checkpoint) != prior['checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    metadata = {'pack_id': PACK, 'inputs': inputs, 'seeds': SEEDS, 'modes': MODES, 'weights': 'ema',
                'step': 10000, 'checkpoint_sha256': prior['checkpoint_sha256'],
                'voice_prompt_sha256': prior['voice_prompt_sha256'], 'tokenizer_sha256': prior['tokenizer_sha256'],
                'source_validation_sha256': expected, 'final_test_used': False,
                'repair_policy': 'reviewed_period', 'global_repair_enabled': False,
                'eos_threshold': -4.0, 'duration_cap_seconds': 90,
                'design': '10 natural 20-30 word utterances, 10 composite 31-50 and 10 composite 51-80 word passages; whole=max_tokens10000 verified one chunk, automatic=max_tokens50, sentences=independent sentence calls from same voice prompt; no added gaps in generated audio; fixed initial seed per comparison, no seed reset between sentence calls'}
    (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    (output / 'metadata.sha256').write_text(sha(output / 'metadata.json'))
    (output / 'lineage-private.json').write_text(json.dumps(lineage, ensure_ascii=False, indent=2))
    print(json.dumps({'inputs': len(inputs), 'by_band': {b: [i['word_count'] for i in inputs if i['band'] == b] for b in ['20-30', '31-50', '51-80']}, 'metadata_sha256': sha(output / 'metadata.json')}), flush=True)


def generate(root, shard):
    import numpy as np
    import soundfile as sf
    import threading
    import torch
    import yaml
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import split_into_best_sentences, prepare_text_prompt
    root = Path(root)
    output = root / PACK
    metadata = json.loads((output / 'metadata.json').read_text())
    if sha(output / 'metadata.json') != (output / 'metadata.sha256').read_text():
        raise ValueError('Metadata changed')
    checkpoint = root / 'continuation-10000/run/checkpoint_00010000.pt'
    token = root / 'tokenizer/tokenizer.json'
    if sha(checkpoint) != metadata['checkpoint_sha256'] or sha(token) != metadata['tokenizer_sha256']:
        raise ValueError('Model assets changed')
    cfg = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    cfg['flow_lm']['lookup_table']['tokenizer_path'] = str(token)
    cfg['replace_characters'] = {}
    path = output / ('inference-' + str(shard) + '.yaml')
    path.write_text(yaml.safe_dump(cfg))
    torch.set_num_threads(2)
    model = TTSModel.load_model(config=path, checkpoint=checkpoint)
    model.eos_threshold = metadata['eos_threshold']
    decisions = [json.loads(s) for s in (root.parents[1] / 'quality-review-decisions/2026-11-24/review-decisions.jsonl').read_text().splitlines()]
    voice = next(v for v in decisions if v['keep_decision'] and v['source_audio_sha256'] == metadata['voice_prompt_sha256'])
    if sha(voice['audio_path']) != metadata['voice_prompt_sha256']:
        raise ValueError('Voice changed')
    state = model.get_state_for_audio_prompt(Path(voice['audio_path']))
    results = []
    for item in metadata['inputs']:
        if item['id'] % 6 != shard:
            continue
        for seed in SEEDS:
            for mode in MODES:
                result_path = output / ('result-' + str(item['id']) + '-' + str(seed) + '-' + mode + '.json')
                if result_path.exists():
                    cached = json.loads(result_path.read_text())
                    if cached['metadata_sha256'] == sha(output / 'metadata.json') and sha(output / cached['audio']) == cached['sha256']:
                        results.append(cached)
                        continue
                texts = item['sentence_parts'] if mode == 'sentences' else [item['text']]
                max_tokens = 50 if mode == 'automatic' else 10000
                prepared = []
                for text in texts:
                    chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer, text, max_tokens,
                        model.pad_with_spaces_for_short_inputs, remove_semicolons=model.remove_semicolons,
                        append_terminal_punctuation=model.append_terminal_punctuation,
                        capitalize_first_letter=model.capitalize_first_letter, replace_characters=model.replace_characters)
                    if mode != 'automatic' and len(chunks) != 1:
                        raise ValueError('Requested unsplit call was split')
                    prepared.extend(prepare_text_prompt(c, model.pad_with_spaces_for_short_inputs, model.remove_semicolons,
                        model.append_terminal_punctuation, model.capitalize_first_letter, model.replace_characters)[0] for c in chunks)
                if words(' '.join(prepared)) != words(item['text']):
                    raise ValueError('Inference changed lexical content')
                torch.manual_seed(seed)
                parts, total, capped = [], 0, False
                stop = threading.Event()
                for text in texts:
                    stream = model.generate_audio_stream(state, text, max_tokens=max_tokens, copy_state=True, stop=stop)
                    for part in stream:
                        part = part.detach().cpu().flatten()
                        room = int(metadata['duration_cap_seconds'] * model.sample_rate) - total
                        parts.append(part[:room])
                        total += min(room, len(part))
                        if total >= metadata['duration_cap_seconds'] * model.sample_rate:
                            capped = True
                            stop.set()
                            stream.close()
                            break
                    if capped:
                        break
                audio = torch.cat(parts).numpy() if parts else np.array([])
                if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
                    raise ValueError('Invalid waveform')
                filename = 'audio/ema-' + str(item['id']) + '-' + str(seed) + '-' + mode + '.wav'
                sf.write(output / filename, audio, model.sample_rate, subtype='PCM_16')
                result = {'input_id': item['id'], 'seed': seed, 'mode': mode, 'weights': 'ema', 'audio': filename,
                          'seconds': len(audio) / model.sample_rate, 'capped': capped, 'prepared_chunks': prepared,
                          'chunk_count': len(prepared), 'sha256': sha(output / filename),
                          'metadata_sha256': sha(output / 'metadata.json')}
                result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
                results.append(result)
                print(json.dumps({k: result[k] for k in ['input_id', 'seed', 'mode', 'seconds', 'capped', 'chunk_count']}), flush=True)
    (output / ('results-' + str(shard) + '.json')).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (output / ('_SUCCESS-' + str(shard))).touch()


def collect(root):
    import zipfile
    root = Path(root)
    output = root / PACK
    metadata = json.loads((output / 'metadata.json').read_text())
    if sha(output / 'metadata.json') != (output / 'metadata.sha256').read_text():
        raise ValueError('Metadata changed')
    results = []
    for shard in range(6):
        if not (output / ('_SUCCESS-' + str(shard))).exists():
            raise ValueError('Incomplete shard')
        results.extend(json.loads((output / ('results-' + str(shard) + '.json')).read_text()))
    expected = {(i['id'], seed, mode) for i in metadata['inputs'] for seed in SEEDS for mode in MODES}
    if len(results) != len(expected) or {(r['input_id'], r['seed'], r['mode']) for r in results} != expected:
        raise ValueError('Incomplete condition coverage')
    for result in results:
        if sha(output / result['audio']) != result['sha256']:
            raise ValueError('Audio changed')
    manifest = root.parents[1] / 'yoruba-candidates/2026-11-24-user-review-v1/manifests/validation.jsonl'
    if sha(manifest) != metadata['source_validation_sha256']:
        raise ValueError('Source validation changed')
    report = dict(metadata, metadata_sha256=sha(output / 'metadata.json'), results=results,
                  quality_accepted=False, linguistic_review='pending', source_data_modified=False)
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(root / (PACK + '.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in output.rglob('*'):
            if path.is_file() and (path.suffix == '.wav' or path.name in ['report.json', 'metadata.json']):
                archive.write(path, path.relative_to(output))
    (output / '_SUCCESS').touch()
    print(json.dumps({'clips': len(results), 'caps': sum(r['capped'] for r in results)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', choices=['prepare', 'generate', 'collect'], required=True)
    parser.add_argument('--shard', type=int, choices=range(6))
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.root)
    elif args.mode == 'collect':
        collect(args.root)
    else:
        if args.shard is None:
            parser.error('--shard required')
        generate(args.root, args.shard)
