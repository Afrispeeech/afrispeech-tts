"""Broader development-only punctuation stress tests, with source/seed/weight controls."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import zipfile

from diagnose_pocket_yoruba import words
from pocket_inference_text import normalize_inference_text, WORD
from prepare_mms_training_data import sha

SEEDS = [20261206, 20261207, 20261208]
BOUNDARY = re.compile(r'(?<![!?\.])\.(?=\s+\S)|,(?=\s+\S)')


def build_conditions(text, natural_malformed=False):
    if natural_malformed:
        if text.count('!.') != 1:raise ValueError('Expected reviewed natural boundary')
        stressed = text
        boundary_kind = 'natural malformed punctuation'
    else:
        if normalize_inference_text(text, 'reviewed_period') != (text, []):
            raise ValueError('Untouched control must be a repair no-op')
        match = BOUNDARY.search(text)
        if match is None:raise ValueError('No suitable existing punctuation boundary')
        stressed = text[:match.start()] + '!.' + text[match.end():]
        boundary_kind = 'period' if match.group() == '.' else 'comma'
    repaired, edits = normalize_inference_text(stressed, 'reviewed_period')
    if len(edits) != 1:raise ValueError('Expected one narrowly scoped repair')
    conditions = [{'id': 'untouched', 'label': 'Untouched source input', 'text': text},
                  {'id': 'stressed', 'label': 'Internal exclamation plus period', 'text': stressed},
                  {'id': 'repaired', 'label': 'Opt-in period repair', 'text': repaired}]
    if natural_malformed:
        conditions.append({'id': 'keep_exclamation', 'label': 'Keep exclamation, remove extra period',
                           'text': re.sub(r'!\.(?=\s+\S)', '!', text, count=1)})
    for case in conditions:
        if WORD.findall(case['text']) != WORD.findall(text):raise ValueError('Stress test changed words or tone marks')
    return conditions, {'boundary_kind': boundary_kind, 'repair_edits': edits,
                        'repair_identical_to_source': repaired == text,
                        'untouched_is_repair_noop': normalize_inference_text(text, 'reviewed_period') == (text, [])}


def prepare(root):
    import soundfile as sf
    root = Path(root)
    old = json.loads((root / 'continuation-review-10000/continuation-review.json').read_text())
    candidate = root.parents[1] / 'yoruba-candidates/2026-11-24-user-review-v1'
    manifest = candidate / 'manifests/validation.jsonl'
    expected = json.loads((candidate / 'report.json').read_text())['splits']['validation']['sha256']
    if sha(manifest) != expected:raise ValueError('Source validation manifest changed')
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    prior_texts = {p['text'] for p in old['prompts']}
    original = next(p for p in old['prompts'] if p['id'] == 4)
    reviewed = next(row for row in rows if row['text'] == original['text'])
    eligible = []
    for row in rows:
        if row['text'] in prior_texts or row.get('quality_review_flags') or row['split'] != 'validation':continue
        if not 2.4 <= row['duration_sec'] <= 12 or not 8 <= len(row['text'].split()) <= 24:continue
        if '!.' in row['text'] or BOUNDARY.search(row['text']) is None:continue
        match = BOUNDARY.search(row['text'])
        key = hashlib.sha256(('punct-v2:' + row['utterance_id']).encode()).hexdigest()
        eligible.append((0 if match.group() == '.' else 1, key, row))
    selected = [reviewed]
    seen = {tuple(WORD.findall(text.casefold())) for text in prior_texts}
    for _, _, row in sorted(eligible, key=lambda item:item[:2]):
        identity = tuple(WORD.findall(row['text'].casefold()))
        if identity in seen:continue
        selected.append(row);seen.add(identity)
        if len(selected) == 5:break
    if len(selected) != 5:raise ValueError('Insufficient eligible additional validation sentences')
    output = root / 'punctuation-validation-v2'
    output.mkdir(exist_ok=False)
    (output / 'audio').mkdir()
    inputs, lineage = [], []
    for index, row in enumerate(selected):
        conditions, checks = build_conditions(row['text'], natural_malformed=index == 0)
        audio, rate = sf.read(row['audio_path'])
        reference = 'audio/reference-' + str(index) + '.wav'
        sf.write(output / reference, audio, rate, subtype='PCM_16')
        inputs.append({'id': index, 'source_text': row['text'], 'word_count': len(row['text'].split()),
            'source_type': 'reviewed natural malformed example' if index == 0 else 'synthetic punctuation stress test',
            'reference': reference, 'reference_seconds': len(audio)/rate, 'reference_sha256': sha(output/reference),
            'conditions': conditions, 'checks': checks})
        lineage.append({'id': index, 'utterance_id': row['utterance_id'], 'audio_path': row['audio_path'], 'split': row['split']})
    checkpoint = root / 'continuation-10000/run/checkpoint_00010000.pt'
    if sha(checkpoint) != old['variants'][0]['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    metadata = {'pack_id': 'punctuation-validation-v2', 'step': 10000, 'inputs': inputs, 'seeds': SEEDS,
        'weights': ['raw', 'ema'], 'eos_threshold': -4.0, 'checkpoint_sha256': sha(checkpoint),
        'voice_prompt_sha256': old['voice_prompt_sha256'], 'tokenizer_sha256': old['tokenizer_sha256'],
        'source_validation_sha256': expected, 'source_validation_rows': len(rows),
        'final_test_used': False, 'global_repair_enabled': False,
        'design': 'one reviewed natural malformed example plus four new validation controls; synthetic corruption explicitly labelled; identical text within a seed/weight reuses the same clip'}
    (output/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,separators=(',',':')))
    (output/'metadata.sha256').write_text(sha(output/'metadata.json'))
    (output/'lineage-private.json').write_text(json.dumps(lineage,ensure_ascii=False,indent=2))
    (output/'_PREPARED').touch()
    print(json.dumps({'inputs':len(inputs),'new_inputs':4,'seeds':SEEDS,
        'boundary_types':[item['checks']['boundary_kind'] for item in inputs]}),flush=True)


def generate(root, kind):
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import split_into_best_sentences, prepare_text_prompt
    root = Path(root)
    output = root / 'punctuation-validation-v2'
    if sha(output/'metadata.json') != (output/'metadata.sha256').read_text():raise ValueError('Metadata changed')
    metadata = json.loads((output/'metadata.json').read_text())
    if kind not in metadata['weights']:raise ValueError('Unexpected weights')
    checkpoint = root/'continuation-10000/run/checkpoint_00010000.pt'
    if sha(checkpoint) != metadata['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    token = root/'tokenizer/tokenizer.json'
    if sha(token) != metadata['tokenizer_sha256']:raise ValueError('Tokenizer changed')
    cfg = yaml.safe_load((root/'teacher-local.yaml').read_text())
    cfg['flow_lm']['lookup_table']['tokenizer_path'] = str(token)
    cfg['replace_characters'] = {}
    path = output/('inference-'+kind+'.yaml')
    path.write_text(yaml.safe_dump(cfg))
    torch.set_num_threads(2)
    model = TTSModel.load_model(config=path,checkpoint=checkpoint)
    if kind == 'raw':model.load_training_checkpoint(checkpoint,use_ema=False)
    model.eos_threshold = -4.0
    decisions = [json.loads(s) for s in (root.parents[1]/'quality-review-decisions/2026-11-24/review-decisions.jsonl').read_text().splitlines()]
    voice = next(v for v in decisions if v['keep_decision'] and v['source_audio_sha256']==metadata['voice_prompt_sha256'])
    if sha(voice['audio_path']) != metadata['voice_prompt_sha256']:raise ValueError('Voice changed')
    state = model.get_state_for_audio_prompt(Path(voice['audio_path']))
    results = []
    for item in metadata['inputs']:
        for seed in metadata['seeds']:
            cache = {}
            for condition in item['conditions']:
                identity = condition['text']
                if identity in cache:
                    result = dict(cache[identity],condition=condition['id'],reused_from=cache[identity]['condition'])
                else:
                    chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer,identity,50,
                        model.pad_with_spaces_for_short_inputs,remove_semicolons=model.remove_semicolons,
                        append_terminal_punctuation=model.append_terminal_punctuation,
                        capitalize_first_letter=model.capitalize_first_letter,replace_characters=model.replace_characters)
                    prepared = [prepare_text_prompt(c,model.pad_with_spaces_for_short_inputs,model.remove_semicolons,
                        model.append_terminal_punctuation,model.capitalize_first_letter,model.replace_characters)[0] for c in chunks]
                    if words(' '.join(prepared)) != words(identity):raise ValueError('Inference preprocessing changed words')
                    torch.manual_seed(seed)
                    parts,total,capped = [],0,False
                    stream = model.generate_audio_stream(state,identity,copy_state=True)
                    for part in stream:
                        part=part.detach().cpu().flatten();room=20*model.sample_rate-total
                        parts.append(part[:room]);total+=min(room,len(part))
                        if total>=20*model.sample_rate:capped=True;stream.close();break
                    audio=torch.cat(parts).numpy() if parts else np.array([])
                    if not audio.size or not np.isfinite(audio).all() or not np.any(audio):raise ValueError('Invalid waveform')
                    filename='audio/'+kind+'-'+str(item['id'])+'-'+str(seed)+'-'+condition['id']+'.wav'
                    sf.write(output/filename,audio,model.sample_rate,subtype='PCM_16')
                    result={'input_id':item['id'],'weights':kind,'seed':seed,'condition':condition['id'],
                        'audio':filename,'seconds':len(audio)/model.sample_rate,'capped':capped,
                        'prepared_chunks':prepared,'sha256':sha(output/filename)}
                    cache[identity]=result
                results.append(result)
                print(json.dumps({k:result[k] for k in ['input_id','weights','seed','condition','seconds','capped']}),flush=True)
    (output/('results-'+kind+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2))
    (output/('_SUCCESS-'+kind)).touch()
    del model,state
    gc.collect()


def collect(root):
    root=Path(root);output=root/'punctuation-validation-v2'
    if sha(output/'metadata.json')!=(output/'metadata.sha256').read_text():raise ValueError('Metadata changed')
    metadata=json.loads((output/'metadata.json').read_text());results=[]
    for kind in metadata['weights']:
        if not (output/('_SUCCESS-'+kind)).exists():raise ValueError('Generation incomplete')
        results.extend(json.loads((output/('results-'+kind+'.json')).read_text()))
    expected={(item['id'],kind,seed,c['id']) for item in metadata['inputs'] for kind in metadata['weights'] for seed in metadata['seeds'] for c in item['conditions']}
    observed={(r['input_id'],r['weights'],r['seed'],r['condition']) for r in results}
    if observed!=expected or len(results)!=len(expected):raise ValueError('Generation coverage mismatch')
    for result in results:
        if sha(output/result['audio'])!=result['sha256']:raise ValueError('Audio changed')
    source=root.parents[1]/'yoruba-candidates/2026-11-24-user-review-v1/manifests/validation.jsonl'
    if sha(source)!=metadata['source_validation_sha256']:raise ValueError('Source validation changed')
    report=dict(metadata,metadata_sha256=sha(output/'metadata.json'),results=results,
        unique_generated_clips=len({r['audio'] for r in results}),quality_accepted=False,
        linguistic_review='pending',source_data_modified=False)
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(root/'punctuation-validation-v2.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in output.rglob('*'):
            if path.is_file() and (path.suffix=='.wav' or path.name in ['report.json','metadata.json']):archive.write(path,path.relative_to(output))
    (output/'_SUCCESS').touch()
    print(json.dumps({'entries':len(results),'unique_clips':report['unique_generated_clips'],
                      'caps':sum(r['capped'] for r in results)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--mode',choices=['prepare','generate','collect'],required=True)
    parser.add_argument('--weights',choices=['raw','ema'])
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.root)
    elif args.mode=='collect':collect(args.root)
    else:
        if args.weights is None:parser.error('--weights required for generation')
        generate(args.root,args.weights)
