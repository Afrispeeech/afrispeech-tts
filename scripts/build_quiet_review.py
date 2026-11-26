#!/usr/bin/env python3
"""Package one quiet original and a labeled gain-only listening preview."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf

from export_native_review import export


def build(review_pack, utterance_id, output, allowed_audio_root):
    review_pack, output = Path(review_pack), Path(output)
    rows = [json.loads(line) for line in (review_pack / 'items.jsonl').read_text(encoding='utf-8').splitlines()]
    matching = [r for r in rows if r['utterance_id'] == utterance_id]
    if len(matching) != 1:
        raise ValueError('Expected one matching review item')
    item = matching[0]
    output.mkdir(parents=True, exist_ok=False)
    (output / 'sample').mkdir()
    (output / 'sample/items.jsonl').write_text(json.dumps(item, ensure_ascii=False) + '\n', encoding='utf-8')
    export(output / 'sample', output / 'review-pack', allowed_audio_root)
    pack = output / 'review-pack'
    saved = json.loads((pack / 'items.jsonl').read_text(encoding='utf-8'))
    audio, rate = sf.read(pack / saved['review_audio'], always_2d=True, dtype='float64')
    peak = float(np.max(np.abs(audio)))
    if not np.isfinite(audio).all() or peak <= 0:
        raise ValueError('Cannot make a gain preview from empty/nonfinite/all-zero audio')
    gain = max(1.0, min(1000.0, 0.7 / peak))
    sf.write(pack / 'gain-preview.wav', audio * gain, rate, subtype='FLOAT')
    decibels = 20 * math.log10(gain)
    page = (pack / 'listen.html').read_text(encoding='utf-8')
    page = page.replace('yoruba-native-review-decisions.jsonl', 'afrispeech-quiet-reference-decisions.jsonl')
    preview = '<aside><h2>Amplified listening aid: +' + format(decibels, '.1f') + ' dB</h2><audio controls preload="none" src="gain-preview.wav"></audio><p>This is a gain-only preview at the original sample rate and length. No trimming or pitch processing was applied. Judge the original recording below; the preview is not a replacement training file. Check whether the spoken content matches the full written sentence. Choose Unsure if the content cannot be determined.</p></aside>'
    (pack / 'listen.html').write_text(page.replace('</header>', '</header>' + preview, 1), encoding='utf-8')
    report = {'items': 1, 'gain_db': decibels, 'gain_multiplier': gain, 'sample_rate': rate,
              'duration_sec': len(audio) / rate, 'source_audio_sha256': saved['source_audio_sha256'],
              'decision_scope': 'Original recording only; gain preview is a listening aid',
              'review_status': 'awaiting fluent Yoruba reviewer', 'original_audio_modified': False}
    (pack / 'preview-provenance.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    shutil.make_archive(str(pack), 'zip', pack)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-pack', type=Path, required=True)
    parser.add_argument('--utterance-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allowed-audio-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.review_pack, args.utterance_id, args.output, args.allowed_audio_root), indent=2))
