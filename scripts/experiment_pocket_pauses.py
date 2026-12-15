"""Test sentence spacing while preserving the reviewed PCM speech samples exactly."""
import argparse
import hashlib
import json
from pathlib import Path
import wave

from prepare_mms_training_data import sha

PACK = 'pacing-preservation-v1'
IDS = [10, 22, 20, 11, 12, 21]
SEEDS = [20261206, 20261207, 20261208]
VARIANTS = ['automatic', 'sentences', 'pause120', 'pause240']


def insert_gaps(pcm, lengths, rate, milliseconds):
    """Keep every original sample in order; add zeros only at quiet boundaries."""
    import numpy as np
    if pcm.dtype != np.int16 or pcm.ndim != 1 or sum(lengths) != len(pcm) or any(n <= 0 for n in lengths):
        raise ValueError('Expected mono PCM16 and exact positive segment lengths')
    count = int(round(rate * milliseconds / 1000))
    parts, checks, inserted = [], [], []
    cursor = 0
    for index, length in enumerate(lengths):
        part = pcm[cursor:cursor + length]
        parts.append(part)
        cursor += length
        if index == len(lengths) - 1:
            continue
        left = part[-min(len(part), int(.01 * rate)):].astype('float64') / 32768
        right = pcm[cursor:cursor + min(lengths[index + 1], int(.01 * rate))].astype('float64') / 32768
        rms = max(float(np.sqrt(np.mean(left ** 2))), float(np.sqrt(np.mean(right ** 2))))
        edge = max(abs(int(pcm[cursor - 1])), abs(int(pcm[cursor]))) / 32768
        safe = rms <= 10 ** (-35 / 20) and edge <= .01
        checks.append({'after_sentence': index + 1, 'quiet_boundary': safe,
                       'edge_abs': edge, 'edge_window_rms_dbfs': float(20 * np.log10(max(rms, 1e-12)))})
        if safe and count:
            start = sum(len(p) for p in parts)
            parts.append(np.zeros(count, dtype=np.int16))
            inserted.append({'start_sample': start, 'samples': count, 'after_sentence': index + 1})
    edited = np.concatenate(parts)
    recovered, cursor = [], 0
    for gap in inserted:
        recovered.append(edited[cursor:gap['start_sample']])
        if np.any(edited[gap['start_sample']:gap['start_sample'] + gap['samples']]):
            raise ValueError('Inserted gap is not silence')
        cursor = gap['start_sample'] + gap['samples']
    recovered.append(edited[cursor:])
    if not np.array_equal(np.concatenate(recovered), pcm):
        raise ValueError('Speech waveform changed')
    return edited, {'inserted_gaps': inserted, 'boundary_checks': checks,
                    'all_original_samples_preserved': True, 'original_sample_count': len(pcm),
                    'added_samples': len(edited) - len(pcm),
                    'original_pcm_sha256': hashlib.sha256(pcm.tobytes()).hexdigest()}


def prepare(root):
    root = Path(root)
    parent = root / 'long-text-validation-v1'
    d = json.loads((parent / 'report.json').read_text())
    if sha(parent / 'metadata.json') != d['metadata_sha256']:
        raise ValueError('Source metadata changed')
    out = root / PACK
    out.mkdir(exist_ok=False)
    (out / 'audio').mkdir()
    metadata = {k: d[k] for k in ['checkpoint_sha256', 'voice_prompt_sha256', 'tokenizer_sha256', 'source_validation_sha256']}
    metadata.update(pack_id=PACK, source_pack_id=d['pack_id'], source_metadata_sha256=d['metadata_sha256'],
                    inputs=[next(i for i in d['inputs'] if i['id'] == id) for id in IDS],
                    seeds=SEEDS, variants=VARIANTS, weights='ema', step=10000,
                    purpose='Preserve baseline C speech samples exactly; test only extra silence at quiet sentence joins.',
                    limitations='Does not slow articulation within sentences or correct existing pronunciation/tone errors. Human reference composites are not continuous prosody ground truth.',
                    quiet_boundary_rule='Both adjacent 10ms RMS <= -35dBFS and endpoint amplitudes <= 0.01; other joins skipped.',
                    source_data_modified=False, final_test_used=False, new_training_submitted=False)
    (out / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    (out / 'metadata.sha256').write_text(sha(out / 'metadata.json'))
    print(json.dumps({'pack_id': PACK, 'inputs': IDS, 'seeds': SEEDS, 'expected_outputs': 72}), flush=True)


def generate(root, shard):
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from pocket_tts import TTSModel
    from diagnose_pocket_yoruba import words
    root = Path(root)
    out, parent = root / PACK, root / 'long-text-validation-v1'
    d = json.loads((out / 'metadata.json').read_text())
    if sha(out / 'metadata.json') != (out / 'metadata.sha256').read_text():
        raise ValueError('Metadata changed')
    original = json.loads((parent / 'report.json').read_text())
    checkpoint, token = root / 'continuation-10000/run/checkpoint_00010000.pt', root / 'tokenizer/tokenizer.json'
    if sha(checkpoint) != d['checkpoint_sha256'] or sha(token) != d['tokenizer_sha256']:
        raise ValueError('Model asset changed')
    cfg = yaml.safe_load((root / 'teacher-local.yaml').read_text())
    cfg['flow_lm']['lookup_table']['tokenizer_path'] = str(token)
    cfg['replace_characters'] = {}
    config = out / ('inference-' + str(shard) + '.yaml')
    config.write_text(yaml.safe_dump(cfg))
    torch.set_num_threads(2)
    model = TTSModel.load_model(config=config, checkpoint=checkpoint)
    model.eos_threshold = -4.0
    decisions = [json.loads(s) for s in (root.parents[1] / 'quality-review-decisions/2026-11-24/review-decisions.jsonl').read_text().splitlines()]
    voice = next(v for v in decisions if v['keep_decision'] and v['source_audio_sha256'] == d['voice_prompt_sha256'])
    if sha(voice['audio_path']) != d['voice_prompt_sha256']:
        raise ValueError('Voice changed')
    state = model.get_state_for_audio_prompt(Path(voice['audio_path']))
    seed = SEEDS[shard]
    results = []
    for item in d['inputs']:
        controls = {mode: next(r for r in original['results'] if r['input_id'] == item['id'] and r['seed'] == seed and r['mode'] == mode) for mode in ['automatic', 'sentences']}
        for mode, control in controls.items():
            if sha(parent / control['audio']) != control['sha256']:
                raise ValueError('Control changed')
        baseline, sr = sf.read(parent / controls['sentences']['audio'], dtype='int16')
        torch.manual_seed(seed)
        lengths, arrays = [], []
        if words(' '.join(item['sentence_parts'])) != words(item['text']):
            raise ValueError('Sentence parts changed words')
        for text in item['sentence_parts']:
            audio = torch.cat([p.detach().cpu().flatten() for p in model.generate_audio_stream(state, text, max_tokens=10000, copy_state=True)]).numpy()
            if not len(audio) or not np.isfinite(audio).all():
                raise ValueError('Invalid reproduction')
            lengths.append(len(audio))
            arrays.append(audio)
        import io
        buffer = io.BytesIO()
        sf.write(buffer, np.concatenate(arrays), sr, format='WAV', subtype='PCM_16')
        buffer.seek(0)
        reproduced, reproduced_rate = sf.read(buffer, dtype='int16')
        exact = reproduced_rate == sr and np.array_equal(reproduced, baseline)
        for mode, control in controls.items():
            results.append(dict(control, variant=mode, source_pack_audio=control['audio'], reproduction_pcm_exact=exact))
        if not exact:
            for ms in [120, 240]:
                results.append({'input_id': item['id'], 'seed': seed, 'variant': 'pause' + str(ms),
                                'unavailable': True, 'reproduction_pcm_exact': False,
                                'reason': 'C reproduction did not match the reviewed PCM exactly. No boundary offsets inferred and no pause variant created.'})
            print(json.dumps({'input_id': item['id'], 'seed': seed, 'reproduction_pcm_exact': False,
                              'pause_variants': 'unavailable; original B/C controls retained'}), flush=True)
            continue
        for ms in [120, 240]:
            edited, audit = insert_gaps(baseline, lengths, sr, ms)
            filename = 'audio/pause' + str(ms) + '-' + str(item['id']) + '-' + str(seed) + '.wav'
            sf.write(out / filename, edited, sr, subtype='PCM_16')
            decoded, rate = sf.read(out / filename, dtype='int16')
            if rate != sr or not np.array_equal(decoded, edited):
                raise ValueError('PCM export changed samples')
            results.append({'input_id': item['id'], 'seed': seed, 'variant': 'pause' + str(ms),
                            'audio': filename, 'sha256': sha(out / filename), 'seconds': len(edited) / sr,
                            'baseline_seconds': len(baseline) / sr, 'segment_lengths_samples': lengths,
                            'reproduction_pcm_exact': True, 'preservation_audit': audit})
        print(json.dumps({'input_id': item['id'], 'seed': seed, 'reproduction_pcm_exact': True,
                          'eligible_boundaries': sum(c['quiet_boundary'] for c in audit['boundary_checks']),
                          'total_boundaries': len(audit['boundary_checks'])}), flush=True)
    (out / ('results-' + str(shard) + '.json')).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (out / ('_SUCCESS-' + str(shard))).touch()


def collect(root):
    import shutil
    import zipfile
    root = Path(root)
    out, parent = root / PACK, root / 'long-text-validation-v1'
    d = json.loads((out / 'metadata.json').read_text())
    if sha(out / 'metadata.json') != (out / 'metadata.sha256').read_text():
        raise ValueError('Metadata changed')
    results = []
    for shard in range(3):
        if not (out / ('_SUCCESS-' + str(shard))).exists():
            raise ValueError('Incomplete shard')
        results.extend(json.loads((out / ('results-' + str(shard) + '.json')).read_text()))
    expected = {(i['id'], s, v) for i in d['inputs'] for s in SEEDS for v in VARIANTS}
    if len(results) != len(expected) or {(r['input_id'], r['seed'], r['variant']) for r in results} != expected:
        raise ValueError('Incomplete condition coverage')
    for row in results:
        if row.get('unavailable'):
            continue
        if row.get('source_pack_audio'):
            shutil.copyfile(parent / row['source_pack_audio'], out / row['audio'])
        if sha(out / row['audio']) != row['sha256']:
            raise ValueError('Audio changed')
    for item in d['inputs']:
        shutil.copyfile(parent / item['reference'], out / item['reference'])
        if sha(out / item['reference']) != item['reference_sha256']:
            raise ValueError('Reference changed')
    exact_count = sum(r.get('reproduction_pcm_exact', False) for r in results if r['variant'] == 'sentences')
    report = dict(d, metadata_sha256=sha(out / 'metadata.json'), results=results,
                  all_reproductions_pcm_exact=exact_count == len(IDS) * len(SEEDS),
                  exact_reproductions=exact_count, reproduction_attempts=len(IDS) * len(SEEDS),
                  unavailable_variants=sum(r.get('unavailable', False) for r in results),
                  all_available_pause_variants_original_samples_preserved=True,
                  human_review_pending=True, quality_accepted=False)
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(root / (PACK + '.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
        files = {'metadata.json', 'report.json'}
        files.update(r['audio'] for r in results if not r.get('unavailable'))
        files.update(i['reference'] for i in d['inputs'])
        for name in sorted(files):
            archive.write(out / name, name)
    (out / '_SUCCESS').touch()
    print(json.dumps({'condition_slots': len(results), 'exact_reproductions': exact_count,
                      'available_outputs': sum(not r.get('unavailable', False) for r in results),
                      'quiet_joins_added': sum(len(r.get('preservation_audit', {}).get('inserted_gaps', [])) for r in results)}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--mode', choices=['prepare', 'generate', 'collect'], required=True)
    p.add_argument('--shard', type=int, choices=range(3))
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare(a.root)
    elif a.mode == 'collect':
        collect(a.root)
    else:
        if a.shard is None:
            p.error('--shard required')
        generate(a.root, a.shard)
