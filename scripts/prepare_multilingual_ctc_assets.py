"""Reuse the pinned MMS base and verify explicit Igbo/Hausa alignment adapters."""
import argparse
import json
import os
from pathlib import Path
from prepare_mms_training_data import sha


def prepare(source, output, cache):
    os.environ.update(HF_HUB_DISABLE_XET='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_OFFLINE='0', HF_HUB_DOWNLOAD_TIMEOUT='40')
    from huggingface_hub import hf_hub_download, hf_hub_url, get_hf_file_metadata
    source, output = Path(source), Path(output)
    d = json.loads(source.read_text())
    snapshot = Path(d['snapshot'])
    vocab = json.loads((snapshot / 'vocab.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    common = []
    for artifact in d['artifacts']:
        if artifact['name'].startswith('adapter.'):
            continue
        if sha(snapshot / artifact['name']) != artifact['sha256']:
            raise ValueError('Pinned base asset changed')
        common.append(artifact)
    for lang in ['ibo', 'hau']:
        if lang not in vocab:
            raise ValueError('Pinned vocabulary lacks language ' + lang)
        name = 'adapter.' + lang + '.safetensors'
        meta = get_hf_file_metadata(hf_hub_url(d['repo_id'], name, revision=d['revision']))
        path = Path(hf_hub_download(d['repo_id'], name, revision=d['revision'], cache_dir=str(cache)))
        digest = sha(path)
        if len(meta.etag) == 64 and meta.etag != digest:
            raise ValueError('Adapter checksum mismatch')
        if path.parent != snapshot:
            raise ValueError('Adapter and base snapshots differ')
        result = {'repo_id': d['repo_id'], 'revision': d['revision'], 'snapshot': str(snapshot),
                  'target_lang': lang, 'artifacts': common + [{'name': name, 'sha256': digest, 'bytes': path.stat().st_size}],
                  'vocabulary_size': len(vocab[lang]), 'purpose': 'word alignment only; not a trained multilingual TTS model'}
        (output / (lang + '.json')).write_text(json.dumps(result, indent=2))
        print(json.dumps({'target_lang': lang, 'vocabulary_size': len(vocab[lang]), 'adapter_sha256': digest}), flush=True)
    (output / '_SUCCESS').touch()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['source', 'output', 'cache']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.source, a.output, a.cache)
