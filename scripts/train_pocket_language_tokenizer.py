"""Fit a separate Igbo/Hausa tokenizer using training text only; check Unicode round trips."""
import argparse
import json
from pathlib import Path
import sys
from collections import Counter
from prepare_mms_training_data import sha

PROBES = {
    'igbo': ['o', 'ọ', 'ó', 'ò', 'ọ́', 'ọ̀', 'i', 'ị', 'ị́', 'ị̀', 'u', 'ụ', 'ụ́', 'ụ̀', 'n', 'ń', 'ǹ'],
    'hausa': ['b', 'ɓ', 'd', 'ɗ', 'k', 'ƙ', 'y', 'ƴ', "'y", 'a', 'á', 'à', 'ā'],
}


def lossless_piece_tie(ids, reference, piece):
    """Equal piece multisets and identical literal concatenations are unigram score ties."""
    if ids == reference: return False
    left = 0
    while left < min(len(ids), len(reference)) and ids[left] == reference[left]: left += 1
    a, b = ids[left:], reference[left:]
    while a and b and a[-1] == b[-1]: a, b = a[:-1], b[:-1]
    return bool(a and b and Counter(a) == Counter(b) and
                ''.join(piece(i) for i in a) == ''.join(piece(i) for i in b))


def train(pocket, data, output, language):
    pocket, data, output = map(Path, (pocket, data, output))
    report = json.loads((data / 'report.json').read_text())
    corpus = data / 'train-tokenizer-text.txt'
    if not (data / '_SUCCESS').is_file() or report['tokenizer_fit_splits'] != ['train'] or sha(corpus) != report['tokenizer_corpus_sha256']:
        raise ValueError('Incomplete or changed train-only tokenizer corpus')
    sys.path.insert(0, str(pocket))
    from training.scripts.train_tokenizer import main as fit
    from training.scripts.convert_tokenizer import main as convert
    from tokenizers import Tokenizer
    import sentencepiece as spm
    output.mkdir(parents=True, exist_ok=False)
    (output / 'fit-provenance.json').write_text(json.dumps({'language': language, 'fit_split': 'train',
        'corpus_sha256': sha(corpus), 'source_report_sha256': sha(data / 'report.json')}, indent=2))
    prefix = output / language
    fit(str(prefix), [corpus], vocab_size=4000, character_coverage=1.0, model_type='unigram')
    convert(prefix.with_suffix('.model'), out=output / 'tokenizer.json', texts=data / 'validation-unaligned.jsonl')
    tokenizer = Tokenizer.from_file(str(output / 'tokenizer.json'))
    sp = spm.SentencePieceProcessor(model_file=str(prefix.with_suffix('.model')))
    counts, unknown, segmentation_ties = {}, 0, 0
    for name, path in [('train_corpus', corpus), ('validation', data / 'validation-unaligned.jsonl')]:
        count = 0
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                text = line.rstrip('\n') if name == 'train_corpus' else json.loads(line)['transcript']
                encoded = tokenizer.encode(text)
                unknown += encoded.ids.count(tokenizer.token_to_id('<unk>'))
                reference = sp.encode(text, out_type=int)
                if tokenizer.decode(encoded.ids) != text:
                    raise ValueError('Tokenizer changed text: ' + name)
                if encoded.ids != reference:
                    if not lossless_piece_tie(encoded.ids, reference, sp.id_to_piece) or sp.decode(reference) != text:
                        raise ValueError('Tokenizer conversion difference is not a lossless equal-score tie: ' + name)
                    segmentation_ties += 1
                count += 1
        counts[name] = count
    probes = {text: tokenizer.encode(text).ids for text in PROBES[language]}
    if unknown or tokenizer.get_vocab_size() != 4000 or len({tuple(ids) for ids in probes.values()}) != len(probes):
        raise ValueError('Unknown tokens, wrong vocabulary size, or collapsed orthographic contrast')
    if any(tokenizer.decode(ids) != text for text, ids in probes.items()):
        raise ValueError('Orthographic probe did not round trip')
    result = {'language': language, 'fit_split': 'train', 'checked_rows': counts,
              'corpus_sha256': sha(corpus), 'vocabulary_size': 4000, 'unknown_tokens': unknown,
              'exact_text_roundtrip': True, 'exact_sentencepiece_ids': segmentation_ties == 0,
              'equal_score_segmentation_tie_rows': segmentation_ties,
              'runtime_tokenizer': 'frozen tokenizer.json for both training and inference; ties preserve literal text and the exact multiset of model pieces',
              'orthography_probe_ids': probes, 'normalization': 'identity; no tone/letter replacement',
              'model_sha256': sha(prefix.with_suffix('.model')), 'json_sha256': sha(output / 'tokenizer.json'),
              'linguistic_accuracy_established': False}
    (output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['pocket', 'data', 'output']: p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--language', choices=PROBES, required=True)
    a = p.parse_args()
    train(a.pocket, a.data, a.output, a.language)
