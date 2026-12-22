"""Frozen matched listening comparisons for bounded language continuations."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import zipfile
from export_separate_language_listening import LANGUAGES, generate, collect, read, write
from prepare_mms_training_data import sha
from continue_separate_pocket_language import TRANSITIONS

PACK='raw-ema-5000-review-v1'


def pack_for_step(target_step):
    if target_step not in TRANSITIONS:raise ValueError('Unsupported comparison step')
    return 'raw-ema-%d-review-v1' % target_step


def prepare(stage,target_step=5000):
    pack=pack_for_step(target_step);start_step=TRANSITIONS[target_step]
    stage=Path(stage);source=stage/('raw-ema-listening-v1' if start_step==1000 else 'raw-ema-%d-review-v1' % start_step);out=stage/pack
    old=read(source/'report.json');private=read(source/'private-metadata.json')
    if not (source/'_SUCCESS').is_file() or sha(source/'metadata.json')!=old['metadata_sha256'] or sha(source/'private-metadata.json')!=(source/'private-metadata.sha256').read_text():
        raise ValueError('Original listening pack changed')
    expected={(i['id'],w,s) for i in old['inputs'] for w in old['weights'] for s in old['seeds']}
    if len(old['results'])!=len(expected) or {(r['input_id'],r['weights'],r['seed']) for r in old['results']}!=expected:
        raise ValueError('Original RAW/EMA condition coverage is incomplete')
    models={}
    for lang in LANGUAGES:
        root=stage/lang;directory=root/('continuation-'+str(target_step));verified=read(directory/'verification.json');plan=read(directory/'plan.json')
        checkpoint=directory/'run'/('checkpoint_%08d.pt' % target_step)
        if not (directory/'_VERIFIED').is_file() or verified['step']!=target_step or read(directory/'training-exit.json')['exit_code']!=0:
            raise ValueError('Continuation has not passed final reload verification')
        if sha(checkpoint)!=verified['checkpoint_sha256'] or plan['source_review_metadata_sha256']!=old['metadata_sha256']:
            raise ValueError('Checkpoint or original review binding changed')
        original=old['models'][lang]
        if sha(root/'tokenizer/tokenizer.json')!=original['tokenizer_sha256'] or sha(root/'teacher-local.yaml')!=original['teacher_config_sha256']:
            raise ValueError('Comparison tokenizer or inference configuration changed')
        models[lang]=dict(original,step=target_step,checkpoint_sha256=sha(checkpoint),plan_sha256=sha(directory/'plan.json'))
    (out/'audio').mkdir(parents=True,exist_ok=False)
    for row in old['inputs']+list(old['voices'].values()):
        if sha(source/row['audio'])!=row['sha256']:raise ValueError('Original reference changed')
        shutil.copyfile(source/row['audio'],out/row['audio'])
    baselines=[]
    for row in old['results']:
        if sha(source/row['audio'])!=row['sha256']:raise ValueError('Original generated audio changed')
        filename='audio/step'+str(start_step)+'-'+Path(row['audio']).name
        shutil.copyfile(source/row['audio'],out/filename)
        baselines.append(dict(row,audio=filename,step=start_step))
    d=copy.deepcopy(private)
    d.update(pack_id=pack,step=target_step,models=models,baselines=baselines,baseline_models=old['models'],
             baseline_metadata_sha256=old['metadata_sha256'],quality_accepted=False,
             design='Matched %d vs %d-step RAW/EMA with the original frozen texts, voice recordings, seeds, tokenizer, EOS and automatic chunking. Historical WAVs are copied byte-for-byte.' % (start_step,target_step))
    write(out/'private-metadata.json',d);(out/'private-metadata.sha256').write_text(sha(out/'private-metadata.json'))
    print(json.dumps({'new_outputs':96,'historical_outputs':len(baselines),'texts':len(d['inputs'])}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--mode',choices=['prepare','generate','collect'],required=True);p.add_argument('--shard',type=int,choices=range(12))
    p.add_argument('--target-step',type=int,choices=sorted(TRANSITIONS),default=5000)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.stage,a.target_step)
    elif a.mode=='collect':
        pack=pack_for_step(a.target_step);collect(a.stage,pack=pack)
        out=a.stage/pack;template=Path(__file__).resolve().parents[1]/'web'/('language-'+str(a.target_step)+'-review')
        for name in ['index.html','app.js']:shutil.copyfile(template/name,out/name)
        (out/'data.js').write_text('window.LISTENING_DATA='+json.dumps(read(out/'report.json'),ensure_ascii=False)+';\n',encoding='utf-8')
        with zipfile.ZipFile(a.stage/(pack+'.zip'),'a',zipfile.ZIP_DEFLATED) as z:
            for name in ['index.html','app.js','data.js']:z.write(out/name,name)
        (out/'_WEBAPP_READY').touch()
    else:
        if a.shard is None:p.error('--shard required')
        generate(a.stage,a.shard,pack=pack_for_step(a.target_step),training_dir='continuation-'+str(a.target_step))
