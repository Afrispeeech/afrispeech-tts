#!/usr/bin/env python3
"""Export an offline listening form from an existing native-review sample."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil


def export(sample, output, allowed_audio_root):
    sample, output = Path(sample), Path(output)
    root = Path(allowed_audio_root).resolve(strict=True)
    rows = [json.loads(line) for line in (sample / 'items.jsonl').read_text(encoding='utf-8').splitlines()]
    if not rows or len({r['utterance_id'] for r in rows}) != len(rows):
        raise ValueError('Empty sample or duplicate review IDs')
    paths = []
    for row in rows:
        path = Path(row['audio_path']).resolve(strict=True)
        path.relative_to(root)
        if not path.is_file() or path.suffix.lower() not in {'.flac', '.wav'}:
            raise ValueError('Unsupported review audio')
        paths.append(path)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'audio').mkdir()
    cards = []
    for index, (row, path) in enumerate(zip(rows, paths)):
        name = hashlib.sha256(row['utterance_id'].encode()).hexdigest()[:24] + path.suffix.lower()
        row['review_audio'] = 'audio/' + name
        row['source_audio_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        shutil.copyfile(path, output / row['review_audio'])
        if hashlib.sha256((output / row['review_audio']).read_bytes()).hexdigest() != row['source_audio_sha256']:
            raise ValueError('Audio copy hash mismatch')
        fields = ''.join('<label>' + label + '<select data-field="' + field + '"><option value="">Not reviewed</option><option value="true">Yes</option><option value="false">No</option><option value="unsure">Unsure</option></select></label>' for field, label in [('recording_usable', 'Usable audio?'), ('transcript_correct', 'Transcript matches speech?'), ('tone_correct', 'Written tone marks correct?')])
        cards.append('<article data-index="' + str(index) + '"><h2>' + str(index + 1) + ' · ' + html.escape(row['split']) + ' · ' + html.escape(row['speaker_id']) + '</h2><p class="transcript">' + html.escape(row['text']) + '</p><audio controls preload="none" src="' + html.escape(row['review_audio'], quote=True) + '"></audio><div class="fields">' + fields + '</div><label>Corrected transcript (optional)<textarea data-field="corrected_transcript"></textarea></label><label>Notes<textarea data-field="notes"></textarea></label></article>')
    serialized = json.dumps(rows, ensure_ascii=False).replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    # Saved answers are keyed to this exact sample, not a shared/global review.
    key = hashlib.sha256(serialized.encode()).hexdigest()
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Yoruba transcript and tone review</title>
<style>body{font:17px/1.5 system-ui,sans-serif;background:#f4f5f8;color:#182334;max-width:950px;margin:auto;padding:24px}header,article{background:white;padding:24px;border-radius:12px;margin:18px 0}header{position:relative}h1{font-size:26px}h2{font-size:17px}.transcript{font-size:24px}audio{width:100%}.fields{display:flex;gap:18px;flex-wrap:wrap}label{display:block;margin:12px 0}select,input,textarea,button{font:inherit;padding:8px}textarea{display:block;box-sizing:border-box;width:100%;min-height:55px}button{cursor:pointer;background:#174c43;color:white;border:0;border-radius:6px}#status{font-weight:bold}</style>
<header><h1>Yoruba transcript and tone review</h1><p>Listen to each clip. Check whether the written words match the speech and whether the tone marks are correct. Choose Unsure if you cannot judge. Leave tone and transcript fields unreviewed if you are reviewing audio quality only.</p><p>This sample covers different speakers in all three splits. It is not a curated tone minimal-pair benchmark. The files are original audio copies.</p><label>Reviewer name or ID <input id="reviewer" autocomplete="off"></label><button id="download">Download review decisions</button><p id="status" aria-live="polite"></p><p>Download your decisions before closing. This page attempts to save progress in this browser, but downloaded decisions are the durable copy. Listening or editing a field does not approve a whole dataset.</p></header>
CARDS
<script>
const rows=ROWS, key='afrispeech-native-KEY';
const status=document.getElementById('status'), reviewer=document.getElementById('reviewer');
let answers=rows.map(r=>({recording_usable:r.recording_usable??null,transcript_correct:r.transcript_correct??null,tone_correct:r.tone_correct??null,corrected_transcript:r.corrected_transcript??'',notes:r.notes??''}));
try{const saved=JSON.parse(localStorage.getItem(key));if(saved&&Array.isArray(saved.answers)&&saved.answers.length===rows.length){answers=saved.answers;reviewer.value=saved.reviewer||'';}}catch(e){}
function count(){return answers.filter(a=>['recording_usable','transcript_correct','tone_correct'].some(k=>a[k]!==null)).length;}
function save(){let message=count()+' / '+rows.length+' clips have judgments. ';try{localStorage.setItem(key,JSON.stringify({answers,reviewer:reviewer.value}));message+='Progress saved in this browser; download a copy.';}catch(e){message+='Browser saving unavailable: download to keep your decisions.';}status.textContent=message;}
document.querySelectorAll('article').forEach(card=>{const i=Number(card.dataset.index);card.querySelectorAll('[data-field]').forEach(control=>{const field=control.dataset.field,value=answers[i][field];control.value=value===null?'':String(value);control.addEventListener('change',()=>{answers[i][field]=control.tagName==='SELECT'?(control.value===''?null:control.value==='true'?true:control.value==='false'?false:'unsure'):control.value;save();});});});
reviewer.addEventListener('change',save);save();
document.getElementById('download').addEventListener('click',()=>{if(!reviewer.value.trim()){status.textContent='Enter a reviewer name or ID before downloading.';reviewer.focus();return;}const timestamp=new Date().toISOString();const text=rows.map((r,i)=>{const a=answers[i];const touched=['recording_usable','transcript_correct','tone_correct'].some(k=>a[k]!==null)||Boolean(a.corrected_transcript.trim()||a.notes.trim());return JSON.stringify({...r,...a,reviewer_id:touched?reviewer.value.trim():null,review_status:touched?'review_recorded':'not_reviewed',reviewed_at:touched?timestamp:null});}).join('\\n')+'\\n';const url=URL.createObjectURL(new Blob([text],{type:'application/x-ndjson;charset=utf-8'}));const link=document.createElement('a');link.href=url;link.download='yoruba-native-review-decisions.jsonl';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);status.textContent='Review decisions downloaded. Keep this file and return it for validation.';});
</script></html>'''.replace('CARDS', '\n'.join(cards)).replace('ROWS', serialized).replace('KEY', key)
    (output / 'listen.html').write_text(page, encoding='utf-8')
    (output / 'items.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    summary = {'items': len(rows), 'audio_copied': True, 'status': 'awaiting_native_speaker_review', 'source_sample': str(sample), 'original_audio_modified': False}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    (output / '_SUCCESS').touch()
    shutil.make_archive(str(output), 'zip', output)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allowed-audio-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.sample, args.output, args.allowed_audio_root), indent=2))
