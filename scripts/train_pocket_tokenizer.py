#!/usr/bin/env python3
"""Train the upstream new-language tokenizer and verify exact Yoruba text preservation."""
import argparse
import json
from pathlib import Path
import sys

from prepare_mms_training_data import sha


def train(pocket, data, output):
    pocket, data, output = map(Path, (pocket, data, output))
    if not (data / '_SUCCESS').is_file():
        raise ValueError('Pocket data preparation is incomplete')
    report = json.loads((data / 'report.json').read_text(encoding='utf-8'))
    corpus = data / 'train-tokenizer-text.txt'
    if report['tokenizer_fit_splits'] != ['train'] or sha(corpus) != report['tokenizer_corpus_sha256']:
        raise ValueError('Tokenizer corpus provenance mismatch')
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(pocket))
    from training.scripts.train_tokenizer import main as fit
    from training.scripts.convert_tokenizer import main as convert
    from tokenizers import Tokenizer
    prefix = output / 'yoruba'
    fit(str(prefix), [corpus], vocab_size=4000, character_coverage=1.0, model_type='unigram')
    convert(output / 'yoruba.model', out=output / 'tokenizer.json', texts=data / 'validation-unaligned.jsonl')
    tokenizer = Tokenizer.from_file(str(output / 'tokenizer.json'))
    failures = []
    count = unknown = 0
    with corpus.open(encoding='utf-8') as stream:
        for line in stream:
            text = line.rstrip('\n')
            encoded = tokenizer.encode(text)
            unknown += encoded.ids.count(tokenizer.token_to_id('<unk>'))
            if tokenizer.decode(encoded.ids) != text:
                if len(failures) < 10:
                    failures.append({'text': text, 'decoded': tokenizer.decode(encoded.ids)})
            count += 1
    probes = {t: tokenizer.encode(t).ids for t in ['owó', 'owò', 'òwò', 'owo', 'ọ̀', 'ò', 'ẹ́', 'é']}
    if failures or unknown or len({tuple(v) for v in probes.values()}) != len(probes):
        (output / 'failed-checks.json').write_text(json.dumps({'examples': failures, 'unknown_tokens': unknown, 'probe_ids': probes}, ensure_ascii=False, indent=2), encoding='utf-8')
        raise ValueError('Tokenizer lost text, emitted unknowns, or collapsed an orthographic contrast')
    result = {'fit_split': 'train', 'corpus_rows': count, 'corpus_sha256': sha(corpus),
              'vocabulary_size': tokenizer.get_vocab_size(), 'unknown_tokens': unknown,
              'exact_text_roundtrip': 'passed for all training-corpus rows',
              'orthography_probe_ids': probes, 'normalization': 'identity; source NFC and diacritics preserved',
              'model_sha256': sha(output / 'yoruba.model'), 'json_sha256': sha(output / 'tokenizer.json'),
              'linguistic_accuracy_established': False}
    (output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pocket', 'data', 'output'):parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.pocket, args.data, args.output), ensure_ascii=False, indent=2))
