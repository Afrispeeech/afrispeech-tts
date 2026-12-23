"""Select a reproducible private YECS pilot transfer; preserve original texts/audio."""
import argparse, ast, collections, csv, hashlib, json, re, tarfile, unicodedata
from pathlib import Path

def norm(text):return ' '.join(unicodedata.normalize('NFC',text).split())
def text_key(text):return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in norm(text).casefold()).split())
def alignment_word(word):
    # Timing representation only. The training target is never replaced by this.
    result=''.join(c for c in unicodedata.normalize('NFD',word.lower().replace('’',"'")) if not unicodedata.combining(c) and not unicodedata.category(c).startswith('P'))
    return result if result and all('a'<=c<='z' for c in result) else None
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rank(row):return hashlib.sha256(('yecs-pilot-v1:'+row['audio_id']).encode()).hexdigest()
def eligible(row):
    try:tags=ast.literal_eval(row['language_tags'])
    except (ValueError,SyntaxError):return 'invalid_tags'
    if not isinstance(tags,list) or not tags:return 'invalid_tags'
    try:
        if {x['language'] for x in tags}!={'en','yo'}:return 'not_bilingual_en_yo'
        if norm(row['prompt'])!=norm(' '.join(x['word'] for x in tags)):return 'unresolved_transcript_tag_difference'
        fraction=sum(x['language']=='en' for x in tags)/len(tags)
    except (KeyError,TypeError):return 'invalid_tags'
    if not .1<=fraction<=.9:return 'insufficient_language_mix'
    if not 2.5<=float(row['duration'])<=11.8:return 'duration_outside_pilot_range'
    if len(row['prompt'].split())<6:return 'too_few_words_for_prompt_target'
    if any(alignment_word(w) is None for w in row['prompt'].split()):return 'unsupported_timing_word'
    return None
def choose(rows,hours):
    # Round-robin strata and deterministic ordering favour broad speaker/domain/mix coverage.
    bins=collections.defaultdict(list)
    for r in rows:
        tags=ast.literal_eval(r['language_tags']);frac=sum(x['language']=='en' for x in tags)/len(tags)
        band='english' if frac>.6 else 'yoruba' if frac<.4 else 'balanced'
        bins[(r['speaker_id'],r['domain'],band)].append(r)
    for items in bins.values():items.sort(key=rank,reverse=True)
    keys=sorted(bins,key=lambda x:hashlib.sha256(str(x).encode()).hexdigest())
    chosen=[];seconds=0;counts=collections.Counter()
    while keys and seconds<hours*3600:
        active=[]
        for k in keys:
            while bins[k]:
                r=bins[k].pop();key=text_key(r['prompt'])
                if counts[key]<2:
                    counts[key]+=1;chosen.append(r);seconds+=float(r['duration']);break
            if bins[k]:active.append(k)
            if seconds>=hours*3600:break
        keys=active
    if seconds<hours*3600:raise ValueError('Insufficient eligible duration')
    return chosen
def main(source,out):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=False)
    rows={s:list(csv.DictReader((source/'metadata'/f'{s}_metadata.csv').open(encoding='utf-8-sig',newline=''))) for s in ['train','val']}
    heldout={text_key(r['prompt']) for r in rows['val']};filtered={};rejected=[]
    for split,items in rows.items():
        accepted=[]
        for r in items:
            reason=eligible(r)
            if split=='train' and text_key(r['prompt']) in heldout:reason='validation_text_overlap'
            if reason:rejected.append({'split':split,'audio_id':r['audio_id'],'reason':reason})
            else:accepted.append(r)
        filtered[split]=accepted
    selected={'train':choose(filtered['train'],8),'val':choose(filtered['val'],.3)}
    entries=[]
    for split,items in selected.items():
        for r in items:
            if Path(r['file_name']).name!=r['file_name'] or r['file_name']!=r['audio_id']+'.wav':raise ValueError('Unexpected source filename')
            entries.append({'split':split,'relative_path':'audio/'+split+'/'+r['file_name'],'source_record':r})
    (out/'selection.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in entries),encoding='utf-8')
    (out/'quarantine-metadata.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rejected),encoding='utf-8')
    report={'scope':'8 candidate hours for 6 final code-switch hours; 0.3h validation; no official test data',
        'selected':{s:{'rows':len(v),'hours':sum(float(r['duration']) for r in v)/3600,'speakers':len({r['speaker_id'] for r in v})} for s,v in selected.items()},
        'rejected_metadata':dict(collections.Counter(r['reason'] for r in rejected)),
        'metadata_sha256':{s:digest(source/'metadata'/f'{s}_metadata.csv') for s in rows},
        'selection_sha256':digest(out/'selection.jsonl'),'test_used':False,'linguistic_quality_accepted':False,
        'use':'general multilingual speech adaptation; no individual YECS speaker target, retrieval or cloning demonstration',
        'publisher':'https://mozilladatacollective.com/datasets/cmo09pqp300gbnx07xcl42los','license':'NOODL-1.0; publisher-specific conditions apply'}
    (out/'selection-report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)
    archive=out/'yecs-pilot-source.tar'
    with tarfile.open(archive,'w') as tar:
        for name in ['selection.jsonl','selection-report.json','quarantine-metadata.jsonl']:tar.add(out/name,arcname=name,recursive=False)
        for idx,r in enumerate(entries):
            tar.add(source/r['relative_path'],arcname=r['relative_path'],recursive=False)
            if idx%500==0:print('PACKED',idx,'of',len(entries),flush=True)
    (out/'transfer.json').write_text(json.dumps({'archive':str(archive),'sha256':digest(archive),'bytes':archive.stat().st_size},indent=2)+'\n')
    print('TRANSFER_READY',archive.stat().st_size,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.source,a.out)
