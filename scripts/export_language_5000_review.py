"""Re-use the exact 1,000-step texts/voices/seeds for a matched 5,000-step comparison."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import zipfile
from export_separate_language_listening import LANGUAGES, generate, collect, read, write
from prepare_mms_training_data import sha

PACK='raw-ema-5000-review-v1'


def prepare(stage):
    stage=Path(stage);source=stage/'raw-ema-listening-v1';out=stage/PACK
    old=read(source/'report.json');private=read(source/'private-metadata.json')
    if not (source/'_SUCCESS').is_file() or sha(source/'metadata.json')!=old['metadata_sha256'] or sha(source/'private-metadata.json')!=(source/'private-metadata.sha256').read_text():
        raise ValueError('Original listening pack changed')
    expected={(i['id'],w,s) for i in old['inputs'] for w in old['weights'] for s in old['seeds']}
    if len(old['results'])!=len(expected) or {(r['input_id'],r['weights'],r['seed']) for r in old['results']}!=expected:
        raise ValueError('Original RAW/EMA condition coverage is incomplete')
    models={}
    for lang in LANGUAGES:
        root=stage/lang;directory=root/'continuation-5000';verified=read(directory/'verification.json');plan=read(directory/'plan.json')
        checkpoint=directory/'run/checkpoint_00005000.pt'
        if not (directory/'_VERIFIED').is_file() or verified['step']!=5000 or read(directory/'training-exit.json')['exit_code']!=0:
            raise ValueError('Continuation has not passed final reload verification')
        if sha(checkpoint)!=verified['checkpoint_sha256'] or plan['source_review_metadata_sha256']!=old['metadata_sha256']:
            raise ValueError('Checkpoint or original review binding changed')
        original=old['models'][lang]
        if sha(root/'tokenizer/tokenizer.json')!=original['tokenizer_sha256'] or sha(root/'teacher-local.yaml')!=original['teacher_config_sha256']:
            raise ValueError('Comparison tokenizer or inference configuration changed')
        models[lang]=dict(original,step=5000,checkpoint_sha256=sha(checkpoint),plan_sha256=sha(directory/'plan.json'))
    (out/'audio').mkdir(parents=True,exist_ok=False)
    for row in old['inputs']+list(old['voices'].values()):
        if sha(source/row['audio'])!=row['sha256']:raise ValueError('Original reference changed')
        shutil.copyfile(source/row['audio'],out/row['audio'])
    baselines=[]
    for row in old['results']:
        if sha(source/row['audio'])!=row['sha256']:raise ValueError('Original generated audio changed')
        filename='audio/step1000-'+Path(row['audio']).name
        shutil.copyfile(source/row['audio'],out/filename)
        baselines.append(dict(row,audio=filename,step=1000))
    d=copy.deepcopy(private)
    d.update(pack_id=PACK,step=5000,models=models,baselines=baselines,baseline_models=old['models'],
             baseline_metadata_sha256=old['metadata_sha256'],quality_accepted=False,
             design='Matched 1,000 vs 5,000-step RAW/EMA with the original frozen texts, voice recordings, seeds, tokenizer, EOS and automatic chunking. Original 1,000-step WAVs are copied byte-for-byte.')
    write(out/'private-metadata.json',d);(out/'private-metadata.sha256').write_text(sha(out/'private-metadata.json'))
    print(json.dumps({'new_outputs':96,'historical_outputs':len(baselines),'texts':len(d['inputs'])}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--mode',choices=['prepare','generate','collect'],required=True);p.add_argument('--shard',type=int,choices=range(12))
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.stage)
    elif a.mode=='collect':
        collect(a.stage,pack=PACK)
        out=a.stage/PACK;template=Path(__file__).resolve().parents[1]/'web/language-5000-review'
        for name in ['index.html','app.js']:shutil.copyfile(template/name,out/name)
        (out/'data.js').write_text('window.LISTENING_DATA='+json.dumps(read(out/'report.json'),ensure_ascii=False)+';\n',encoding='utf-8')
        with zipfile.ZipFile(a.stage/(PACK+'.zip'),'a',zipfile.ZIP_DEFLATED) as z:
            for name in ['index.html','app.js','data.js']:z.write(out/name,name)
        (out/'_WEBAPP_READY').touch()
    else:
        if a.shard is None:p.error('--shard required')
        generate(a.stage,a.shard,pack=PACK,training_dir='continuation-5000')
