#!/usr/bin/env python3
"""Use the official Pocket aligner with an explicit, verified Yoruba/Igbo/Hausa MMS adapter."""
import argparse
import json
from pathlib import Path
import random
import sys

from prepare_mms_training_data import sha


def checked_audio_path(path, root, parent_cache):
    path = Path(path)
    if not path.is_absolute() or path.name in ('', '.', '..'):
        raise ValueError('Expected an absolute recording path')
    parent = parent_cache.get(path.parent)
    if parent is None:
        parent = path.parent.resolve(strict=True)
        parent.relative_to(root)
        parent_cache[path.parent] = parent
    # Inputs come from the provenance-checked, frozen dataset manifest. Avoid
    # one metadata RPC per recording on Lustre; the decoder checks file access.
    # This validates the parent boundary, not a file-level symlink policy.
    return parent / path.name


def verify_asset_language(assets, target_lang):
    if target_lang not in {'yor', 'ibo', 'hau'} or assets.get('target_lang') != target_lang:
        raise ValueError('Explicit adapter language does not match requested language')


def align(pocket, manifest, ctc_assets, output, allowed_audio_root, limit=0, shard_index=0, num_shards=1, target_lang='yor'):
    pocket, manifest, ctc_assets, output = map(Path, (pocket, manifest, ctc_assets, output))
    root = Path(allowed_audio_root).resolve(strict=True)
    if not 0 <= shard_index < num_shards or limit < 0:
        raise ValueError('Invalid shard or limit')
    assets = json.loads(ctc_assets.read_text(encoding='utf-8'))
    verify_asset_language(assets, target_lang)
    for artifact in assets['artifacts']:
        if sha(Path(assets['snapshot']) / artifact['name']) != artifact['sha256']:
            raise ValueError('Pinned CTC artifact changed: ' + artifact['name'])
    selected = []
    parent_cache = {}
    with manifest.open(encoding='utf-8') as stream:
        for index, line in enumerate(stream):
            if index % num_shards != shard_index:
                continue
            row = json.loads(line)
            checked_audio_path(row['path'], root, parent_cache)
            selected.append(row)
            if limit and len(selected) >= limit:
                break
    if not selected:
        raise ValueError('No alignment input rows')
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'input.jsonl'
    source.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected), encoding='utf-8')
    sys.path.insert(0, str(pocket))
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    import training.scripts.align_data as upstream
    from training.dataloader.loader import DataLoader
    from training.dataloader.types import Entry
    snapshot = assets['snapshot']
    processor = AutoProcessor.from_pretrained(snapshot, target_lang=target_lang, local_files_only=True)
    vocab = processor.tokenizer.get_vocab()
    expected = json.loads((Path(snapshot) / 'vocab.json').read_text(encoding='utf-8'))[target_lang]
    if vocab != expected:
        raise ValueError('Loaded processor vocabulary is not the selected language vocabulary')
    model = Wav2Vec2ForCTC.from_pretrained(snapshot, target_lang=target_lang, ignore_mismatched_sizes=True,
                                         local_files_only=True, torch_dtype=torch.bfloat16).to('cuda').eval()
    if model.config.vocab_size != len(vocab):
        raise ValueError('CTC head and selected language vocabulary size differ')
    from safetensors.torch import load_file
    adapter = load_file(str(Path(snapshot) / ('adapter.' + target_lang + '.safetensors')))
    state = model.state_dict()
    if any(key not in state or not torch.equal(state[key].detach().cpu(), value.to(state[key].dtype))
           for key, value in adapter.items()):
        raise ValueError('Loaded selected language adapter/head weights do not match the pinned adapter')
    del adapter, state

    class NormalizedCTC(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, samples, attention_mask):
            # Match Wav2Vec2FeatureExtractor normalization independently for each true length.
            values = samples.float()
            mask = attention_mask.to(values.dtype)
            count = mask.sum(-1, keepdim=True)
            mean = (values * mask).sum(-1, keepdim=True) / count
            variance = (((values - mean) ** 2) * mask).sum(-1, keepdim=True) / count
            if processor.feature_extractor.do_normalize:
                values = ((values - mean) * torch.rsqrt(variance + 1e-7)) * mask
            return self.network(values.to(self.network.dtype), attention_mask=attention_mask)

        def _get_feat_extract_output_lengths(self, length):
            return self.network._get_feat_extract_output_lengths(length)

    normalized = NormalizedCTC(model)

    def load_yoruba(name, device):
        if name != snapshot or device.type != 'cuda':
            raise ValueError('Unexpected CTC model or device')
        return normalized, vocab, processor.tokenizer.pad_token_id, vocab[processor.tokenizer.word_delimiter_token], upstream.case_fold_for(vocab), processor.feature_extractor.sampling_rate, False

    upstream._load_ctc_model = load_yoruba
    upstream.main(str(source), str(output / 'upstream-aligned.jsonl'), model=snapshot,
                  resume=False, device='cuda', shard=None, batch_size=32, sort_window=256)
    originals = {row['path']: row for row in selected}
    accepted, quarantined, seen = [], [], set()
    loader = object.__new__(DataLoader)
    loader.max_voice_prompt_sec = 5.0
    loader.max_duration_sec = 12.0
    loader.rng = random.Random(20261206)
    with (output / 'upstream-aligned.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['path'] not in originals or row['path'] in seen or row['transcript'] != originals[row['path']]['transcript']:
                raise ValueError('Alignment changed a transcript or duplicated an input')
            seen.add(row['path'])
            words = row.get('words', [])
            reason = None
            if [w['word'] for w in words] != row['transcript'].split():
                raise ValueError('Word spellings no longer reconstruct the source transcript')
            last_start = -1.0
            for word in words:
                start, end = word['start'], word['end']
                if any(c.isalnum() for c in word['word']) and (start is None or end is None):
                    reason = 'spoken_word_without_timing'
                    break
                if start is not None:
                    if end is None or start < last_start or start < 0 or end <= start or end > row['duration'] + 0.12:
                        reason = 'invalid_word_time_order_or_bounds'
                        break
                    last_start = start
            if reason is None and loader._choose_cut(Entry(**row)) is None:
                reason = 'no_safe_prompt_target_word_cut'
            if reason:
                quarantined.append({'path': row['path'], 'reason': reason})
            else:
                accepted.append(row)
    quarantined.extend({'path': path, 'reason': 'upstream_alignment_failed'} for path in originals if path not in seen)
    if len(accepted) + len(quarantined) != len(selected):
        raise ValueError('Alignment accounting mismatch')
    (output / 'aligned.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in accepted), encoding='utf-8')
    (output / 'quarantined.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in quarantined), encoding='utf-8')
    report = {'input_rows': len(selected), 'accepted_rows': len(accepted), 'quarantined_rows': len(quarantined),
              'scope': 'limited alignment calibration' if limit else 'full selected manifest',
              'shard_index': shard_index, 'num_shards': num_shards,
              'input_manifest_sha256': sha(manifest), 'ctc_revision': assets['revision'], 'target_lang': target_lang,
              'ctc_vocabulary_size': len(vocab), 'waveform_normalization': 'MMS feature-extractor per-utterance zero mean/unit variance',
              'transcripts_modified': False, 'source_audio_modified': False, 'linguistic_approval': False,
              'accepted_declared_hours': sum(r['duration'] for r in accepted) / 3600}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if not accepted:
        raise ValueError('No safely aligned rows; do not train')
    (output / '_SUCCESS').touch()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pocket', 'manifest', 'ctc-assets', 'output', 'allowed-audio-root'):parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--target-lang', choices=['yor', 'ibo', 'hau'], required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(align(args.pocket, args.manifest, args.ctc_assets, args.output, args.allowed_audio_root,
                           args.limit, args.shard_index, args.num_shards, args.target_lang), indent=2))
