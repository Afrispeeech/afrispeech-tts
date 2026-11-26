#!/usr/bin/env python3
"""Package baseline synthesis and the matching reference clips for listening."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil


def export(baseline, review_pack, output):
    baseline, review_pack, output = map(Path, (baseline, review_pack, output))
    if not all((p / '_SUCCESS').exists() for p in (baseline, review_pack)):
        raise ValueError('Incomplete baseline or review pack')
    report = json.loads((baseline / 'report.json').read_text(encoding='utf-8'))
    items = {r['utterance_id']: r for r in map(json.loads, (review_pack / 'items.jsonl').read_text(encoding='utf-8').splitlines())}
    output.mkdir(parents=True, exist_ok=False)
    cards = []
    for i, result in enumerate(report['results'], 1):
        item = items[result['utterance_id']]
        if result['text'] != item['text']:
            raise ValueError('Reference transcript mismatch')
        generated = (baseline / result['audio_file']).resolve(strict=True)
        generated.relative_to(baseline.resolve())
        reference = (review_pack / item['review_audio']).resolve(strict=True)
        reference.relative_to(review_pack.resolve())
        if hashlib.sha256(reference.read_bytes()).hexdigest() != item['source_audio_sha256']:
            raise ValueError('Reference hash mismatch')
        gen_name = 'mms-' + str(i).zfill(3) + '.wav'
        ref_name = 'reference-' + str(i).zfill(3) + reference.suffix
        shutil.copyfile(generated, output / gen_name)
        shutil.copyfile(reference, output / ref_name)
        cards.append('<article><h2>Sample ' + str(i) + '</h2><p>' + html.escape(item['text']) + '</p><label>Original recording<audio controls preload="none" src="' + ref_name + '"></audio></label><label>Unmodified MMS Yoruba<audio controls preload="none" src="' + gen_name + '"></audio></label></article>')
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MMS Yoruba reference baseline</title><style>body{font:18px/1.5 system-ui;max-width:850px;margin:auto;padding:25px;background:#f4f5f8;color:#182334}article{background:white;padding:24px;border-radius:12px;margin:20px 0}audio{display:block;width:100%;margin-bottom:20px}h2{font-size:20px}article p{font-size:24px}</style><h1>MMS Yoruba reference baseline</h1><p>Compare the words, pronunciation, tone, and naturalness. These ' + str(len(cards)) + ' held-out prompts were synthesized with the original cached MMS checkpoint. No Afrispeech training has happened. The MMS voice differs from the reference speakers; this is not a voice-cloning comparison.</p><p>Both the reference transcripts and generated speech still need native-speaker review. Successful synthesis does not establish tone accuracy.</p>' + '\n'.join(cards) + '</html>'
    (output / 'listen.html').write_text(page, encoding='utf-8')
    (output / 'report.json').write_bytes((baseline / 'report.json').read_bytes())
    (output / '_SUCCESS').touch()
    shutil.make_archive(str(output), 'zip', output)
    return {'items': len(cards), 'output': str(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--review-pack', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.baseline, args.review_pack, args.output)))
