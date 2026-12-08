"""Controlled development-only punctuation and isolated-clause tests; never rewrite source data."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import zipfile

from diagnose_pocket_yoruba import words
from prepare_mms_training_data import sha


def make_cases(text):
    if text.count('!.') != 1:raise ValueError('Expected the reviewed punctuation boundary exactly once')
    first, last = (part.strip() for part in text.split('!.'))
    if not first or not last:raise ValueError('Both clauses are required')
    cases = [{'id': 'original', 'label': 'Original punctuation', 'text': text, 'full_sentence': True},
             {'id': 'period', 'label': 'Single period', 'text': first + '. ' + last, 'full_sentence': True},
             {'id': 'comma', 'label': 'Comma', 'text': first + ', ' + last, 'full_sentence': True},
             {'id': 'no_internal_punctuation', 'label': 'No internal punctuation', 'text': first + ' ' + last, 'full_sentence': True},
             {'id': 'first_clause', 'label': 'First clause alone', 'text': first + '!', 'full_sentence': False},
             {'id': 'last_clause', 'label': 'Ending clause alone', 'text': last, 'full_sentence': False}]
    for case in cases:
        case['word_count'] = len(words(case['text']))
        if case['full_sentence'] and words(case['text']) != words(text):raise ValueError('Punctuation test changed words')
    return cases


def probe(root):
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import split_into_best_sentences, prepare_text_prompt
    root = Path(root)
    original = json.loads((root / 'diagnostics-v1/diagnostics.json').read_text())
    prior = json.loads((root / 'continuation-review-10000/continuation-review.json').read_text())
    prompt = next(p for p in prior['prompts'] if p['id'] == 4)
    cases = make_cases(prompt['text'])
    checkpoint = root / 'continuation-10000/run/checkpoint_00010000.pt'
    checkpoint_hash = sha(checkpoint)
    if checkpoint_hash != prior['variants'][0]['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    token = root / 'tokenizer/tokenizer.json'
    if sha(token) != prior['tokenizer_sha256']:raise ValueError('Tokenizer changed')
    output = root / 'punctuation-probe-v1'
    output.mkdir(exist_ok=False)
    (output / 'audio').mkdir()
    config = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    config['flow_lm']['lookup_table']['tokenizer_path'] = str(token)
    config['replace_characters'] = {}
    cfg = output / 'inference-local.yaml'
    cfg.write_text(yaml.safe_dump(config))
    decisions = [json.loads(s) for s in (root.parents[1] / 'quality-review-decisions/2026-11-24/review-decisions.jsonl').read_text().splitlines()]
    voice = next(v for v in decisions if v['keep_decision'] and v['source_audio_sha256'] == prior['voice_prompt_sha256'])
    if sha(voice['audio_path']) != prior['voice_prompt_sha256']:raise ValueError('Voice changed')
    reference = output / 'audio/reference.wav'
    shutil.copyfile(root / 'diagnostics-v1' / prompt['reference'], reference)
    torch.set_num_threads(2)
    results = []
    for kind in ('raw', 'ema'):
        model = TTSModel.load_model(config=cfg, checkpoint=checkpoint)
        if kind == 'raw':model.load_training_checkpoint(checkpoint, use_ema=False)
        model.eos_threshold = -4.0
        state = model.get_state_for_audio_prompt(Path(voice['audio_path']))
        for case in cases:
            path = output / ('audio/' + kind + '-' + case['id'] + '.wav')
            if case['id'] == 'original':
                item = next(r for r in prior['results'] if r['prompt_id'] == 4 and r['variant'] == '10000-'+kind+'-eos4')
                source = root / 'continuation-review-10000' / item['audio']
                if sha(source) != item['sha256']:raise ValueError('Original clip changed')
                shutil.copyfile(source, path)
                seconds, capped, prepared = item['seconds'], item['capped'], item['prepared_chunks']
            else:
                chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer, case['text'], 50,
                    model.pad_with_spaces_for_short_inputs, remove_semicolons=model.remove_semicolons,
                    append_terminal_punctuation=model.append_terminal_punctuation,
                    capitalize_first_letter=model.capitalize_first_letter, replace_characters=model.replace_characters)
                prepared = [prepare_text_prompt(c, model.pad_with_spaces_for_short_inputs, model.remove_semicolons,
                    model.append_terminal_punctuation, model.capitalize_first_letter, model.replace_characters)[0] for c in chunks]
                if words(' '.join(prepared)) != words(case['text']):raise ValueError('Inference preprocessing changed words')
                torch.manual_seed(prior['seed'])
                parts, total, capped = [], 0, False
                stream = model.generate_audio_stream(state, case['text'], copy_state=True)
                for part in stream:
                    part = part.detach().cpu().flatten()
                    room = 20 * model.sample_rate - total
                    parts.append(part[:room]);total += min(room, len(part))
                    if total >= 20 * model.sample_rate:
                        capped = True;stream.close();break
                audio = torch.cat(parts).numpy() if parts else np.array([])
                if not audio.size or not np.isfinite(audio).all() or not np.any(audio):raise ValueError('Invalid waveform')
                sf.write(path, audio, model.sample_rate, subtype='PCM_16')
                seconds = len(audio) / model.sample_rate
            result = {'case': case['id'], 'weights': kind, 'audio': str(path.relative_to(output)),
                      'seconds': seconds, 'capped': capped, 'prepared_chunks': prepared, 'sha256': sha(path)}
            results.append(result)
            print(json.dumps({k:result[k] for k in ['case','weights','seconds','capped']}),flush=True)
        del state, model
        gc.collect()
    metadata = {'probe_id': 'punctuation-probe-v1', 'step': 10000, 'prompt_id': 4, 'original_text': prompt['text'],
                'cases': cases, 'seed': prior['seed'], 'eos_threshold': -4.0,
                'checkpoint_sha256': checkpoint_hash, 'voice_prompt_sha256': prior['voice_prompt_sha256'],
                'tokenizer_sha256': prior['tokenizer_sha256']}
    (output / 'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,separators=(',',':')))
    report = dict(metadata, results=results, reference='audio/reference.wav', reference_seconds=prompt['reference_seconds'],
                  reference_sha256=sha(reference), metadata_sha256=sha(output/'metadata.json'),
                  original_data_modified=False, punctuation_cause_established=False, linguistic_review='pending',
                  purpose='development diagnostics; isolated clauses are separate inputs, not a full-sentence model result')
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (output/'_SUCCESS').touch()
    with zipfile.ZipFile(root/'punctuation-probe-v1.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in output.rglob('*'):
            if path.is_file() and path.suffix!='.yaml':archive.write(path,path.relative_to(output))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    probe(parser.parse_args().root)
