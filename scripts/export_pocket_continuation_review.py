"""Generate matched raw/EMA examples from a completed 5000- or 10000-step continuation."""
import argparse
import gc
import json
import math
from pathlib import Path
import time
import zipfile

from diagnose_pocket_yoruba import words
from prepare_mms_training_data import sha


def export(root, step=5000):
    if step not in (5000, 10000):raise ValueError('Unsupported completed continuation')
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import split_into_best_sentences, prepare_text_prompt

    root = Path(root)
    state = json.loads((Path(__file__).resolve().parents[1] / 'configs/pocket-training-run.local.json').read_text())
    original = json.loads((root / 'diagnostics-v1/diagnostics.json').read_text())
    review_dir = Path(state['owner_review_directory'])
    if sha(review_dir / 'original-review.json') != state['owner_review_sha256']:
        raise ValueError('Owner review changed')
    owner = json.loads((review_dir / 'summary.json').read_text())
    if owner['preferred_comparison_variant'] != '1000-raw-eos4':raise ValueError('Unexpected comparison baseline')
    source = root / ('continuation-' + str(step))
    plan = json.loads((source / 'plan.json').read_text())
    if sha(source / 'config.yaml') != plan['config_sha256']:raise ValueError('Training configuration changed')
    run = source / 'run'
    events = [json.loads(s) for s in (run / 'progress.jsonl').read_text().splitlines()]
    train = [e for e in events if e['type'] == 'train']
    valid = [e for e in events if e['type'] == 'valid']
    if not train or train[-1]['step'] != step:raise ValueError('Continuation is not complete')
    if not all(math.isfinite(v) for e in train + valid for v in e['metrics'].values()):
        raise ValueError('Nonfinite logged metrics')
    if not all(math.isfinite(e['grad_norm']) for e in train):raise ValueError('Nonfinite gradients')
    config = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    token = root / 'tokenizer/tokenizer.json'
    if sha(token) != original['tokenizer_sha256']:raise ValueError('Tokenizer changed')
    config['flow_lm']['lookup_table']['tokenizer_path'] = str(token)
    config['replace_characters'] = {}
    output = root / ('continuation-review-' + str(step))
    output.mkdir(exist_ok=False)
    (output / 'audio').mkdir()
    cfg = output / 'inference-local.yaml'
    cfg.write_text(yaml.safe_dump(config))
    checkpoint = run / ('checkpoint_' + str(step).zfill(8) + '.pt')
    checkpoint_hash = sha(checkpoint)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload['step'] != step:raise ValueError('Saved checkpoint step does not match requested step')
    del payload
    gc.collect()
    decisions = [json.loads(s) for s in (root.parents[1] / 'quality-review-decisions/2026-11-24/review-decisions.jsonl').read_text().splitlines()]
    voice = next(r for r in decisions if r['keep_decision'] and r['source_audio_sha256'] == original['voice_prompt_sha256'])
    if sha(voice['audio_path']) != original['voice_prompt_sha256']:raise ValueError('Voice recording changed')
    torch.set_num_threads(2)
    variants, results = [], []
    for kind in ('raw', 'ema'):
        model = TTSModel.load_model(config=cfg, checkpoint=checkpoint)
        if kind == 'raw':model.load_training_checkpoint(checkpoint, use_ema=False)
        if not all(not p.is_floating_point() or torch.isfinite(p).all() for p in model.state_dict().values()):
            raise ValueError('Nonfinite loaded checkpoint')
        model.eos_threshold = -4.0
        conditioning = model.get_state_for_audio_prompt(Path(voice['audio_path']))
        variant = str(step) + '-' + kind + '-eos4'
        variants.append({'id': variant, 'step': step, 'weights': kind, 'eos_threshold': -4.0,
                         'checkpoint_sha256': checkpoint_hash})
        for prompt in original['prompts']:
            chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer, prompt['text'], 50,
                model.pad_with_spaces_for_short_inputs, remove_semicolons=model.remove_semicolons,
                append_terminal_punctuation=model.append_terminal_punctuation,
                capitalize_first_letter=model.capitalize_first_letter, replace_characters=model.replace_characters)
            prepared = [prepare_text_prompt(c, model.pad_with_spaces_for_short_inputs, model.remove_semicolons,
                model.append_terminal_punctuation, model.capitalize_first_letter, model.replace_characters)[0] for c in chunks]
            if words(' '.join(prepared)) != words(prompt['text']):raise ValueError('Text preprocessing changed words')
            torch.manual_seed(original['seed'])
            pieces, total, capped = [], 0, False
            started = time.perf_counter()
            stream = model.generate_audio_stream(conditioning, prompt['text'], copy_state=True)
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
            if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
                raise ValueError('Invalid generated waveform')
            name = 'audio/' + variant + '-prompt' + str(prompt['id']) + '.wav'
            sf.write(output / name, audio, model.sample_rate, subtype='PCM_16')
            result = {'variant': variant, 'prompt_id': prompt['id'], 'audio': name,
                      'seconds': len(audio) / model.sample_rate, 'capped': capped, 'nonzero': True,
                      'synthesis_seconds': time.perf_counter()-started, 'prepared_chunks': prepared,
                      'sha256': sha(output / name)}
            results.append(result)
            print(json.dumps({k: result[k] for k in ('variant', 'prompt_id', 'seconds', 'capped')}), flush=True)
        del conditioning, model
        gc.collect()
    report = {'prompts': original['prompts'], 'variants': variants, 'results': results,
              'baseline_variant': '5000-raw-eos4' if step == 10000 else owner['preferred_comparison_variant'],
              'baseline_selection_basis': 'owner chat reports 5000 better than 1000' if step == 10000 else 'six owner-rated paired development comparisons',
              'owner_review_sha256': state['owner_review_sha256'], 'owner_review_counts': owner['counts'],
              'review_use': 'development comparison selection and failure priorities; no transcript, training-target, reward, or rate changes',
              'focus': ['complete sentence endings', 'natural speaking rate', 'lexical tone', 'intonation', 'repetition'],
              'voice_prompt_sha256': original['voice_prompt_sha256'], 'tokenizer_sha256': original['tokenizer_sha256'],
              'seed': original['seed'], 'final_validation': valid[-1], 'finite_loaded_weights': True,
              'quality_accepted': False, 'test_set_used_for_tuning': False, 'rl_enabled': False}
    (output / 'continuation-review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (output / '_SUCCESS').touch()
    with zipfile.ZipFile(root / ('continuation-review-' + str(step) + '.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in output.rglob('*'):
            if path.is_file() and path.suffix != '.yaml':archive.write(path, path.relative_to(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--step', type=int, choices=[5000, 10000], default=5000)
    args = parser.parse_args()
    export(args.root, args.step)
