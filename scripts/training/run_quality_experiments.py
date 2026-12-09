"""Fixed v3 improvement experiment: pilot, two candidates, validation lock, then test."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import torch

from scripts.training.cuda_acceptance import equal
from train.common import file_hash, read_json, source_provenance, write_json

OUT=Path('runs/quality-v3')
INITIAL=Path('runs/5090-v2/gpt_large-seed42/best.pt')


def call(module,args,label):
    write_json(OUT/'progress.json',{'status':'running','operation':label,'updated_utc':datetime.now(timezone.utc).isoformat()})
    with (OUT/(label+'.log')).open('w') as log:
        subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True,stdout=log,stderr=subprocess.STDOUT)
    print(label,'complete',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=False);(OUT/'configs').mkdir()
    old=read_json('configs/gpt_large_v2.json')
    configs={}
    for context in (128,256):
        model=OUT/f'configs/model-{context}.json';write_json(model,{**old,'context_length':context})
        settings={'epochs':2,'batch_size':32 if context==128 else 16,'grad_accumulation':2,
                  'learning_rate':0.00015,'weight_decay':0.01,'warmup_steps':100,'min_lr_ratio':0.1,
                  'clip_norm':1.0,'seed':2026,'device':'cuda','precision':'bf16','eval_every':1000,
                  'checkpoint_every':1000,'deterministic':True,'allow_tf32':False,'cudnn_enabled':True}
        configs[context]={'model_config':model.as_posix(),'manifest':f'outputs/v3-expanded/manifest-{context}.json',
                          'train':settings,'purpose':'quality_improvement_v3'}
        write_json(OUT/f'configs/train-{context}.json',configs[context])
    write_json(OUT/'design-lock.json',{'locked_utc':datetime.now(timezone.utc).isoformat(),
        'source':source_provenance(Path('.')),'initial_checkpoint_sha256':file_hash(INITIAL),
        'candidates':configs,'selection':'Minimum native-context validation NLL; lock hash before any v3 test',
        'comparison':'Original v2 GPT-L scores the same v3 holdout at context128; selected model also evaluated at128',
        'budget':'Each candidate sees exactly 2 full epochs of the identical expanded train corpus',
        'quality_prompts':['Hà Nội là','Việt Nam có','Trí tuệ nhân tạo','Trong tương lai','Mặt Trời là','Máy tính là']})
    call('scripts.analysis.evaluate_transfer',['--checkpoint',INITIAL,'--manifest','outputs/v3-expanded/manifest-128.json',
         '--output',OUT/'baseline-validation.json'],'baseline-validation')
    pilot={**configs[256],'train':{**configs[256]['train'],'max_steps':20,'eval_every':20,'checkpoint_every':8}}
    write_json(OUT/'configs/pilot.json',pilot)
    for label,stop,resume in [('continuous',20,False),('resumed',8,False),('resumed',20,True)]:
        folder=OUT/('pilot-'+label)
        args=['--config',OUT/'configs/pilot.json','--init',INITIAL,'--run-dir',folder,'--stop-after-steps',stop]
        if resume:args+=['--resume',folder/'last.pt']
        call('scripts.training.train_quality',args,f'pilot-{label}-{stop}')
    a,b=[torch.load(OUT/f'pilot-{name}/last.pt',map_location='cpu',weights_only=False) for name in ('continuous','resumed')]
    events=[[json.loads(x) for x in (OUT/f'pilot-{name}/metrics.jsonl').read_text().splitlines()] for name in ('continuous','resumed')]
    result={'model_equal':equal(a['model'],b['model']),'optimizer_equal':equal(a['optimizer'],b['optimizer']),
            'train_metrics_equal':[r['train'] for r in events[0]]==[r['train'] for r in events[1]],
            'validation_equal':events[0][-1]['validation']==events[1][-1]['validation']}
    assert all(result.values()),result
    write_json(OUT/'pilot-check.json',result);del a,b
    validations={}
    for context in (128,256):
        folder=OUT/f'context-{context}'
        call('scripts.training.train_quality',['--config',OUT/f'configs/train-{context}.json','--init',INITIAL,'--run-dir',folder],f'train-{context}')
        summary=read_json(folder/'summary.json')
        expected=2*read_json(f'outputs/v3-expanded/manifest-{context}.json')['split']['files']['train']['expected_targets_with_eos']
        assert summary['status']=='completed' and summary['state']['tokens_seen']==expected
        call('scripts.evaluate',['--checkpoint',folder/'best.pt','--manifest',f'outputs/v3-expanded/manifest-{context}.json',
             '--split','val','--device','cuda','--output',folder/'validation.json'],f'validation-{context}')
        validations[context]=read_json(folder/'validation.json')
        assert validations[context]['mean_nll']==summary['state']['best_val_loss']
    selected=min(validations,key=lambda c:validations[c]['mean_nll'])
    checkpoint=OUT/f'context-{selected}/best.pt'
    write_json(OUT/'selection-lock.json',{'selected_context':selected,'checkpoint_sha256':file_hash(checkpoint),
        'validation_results':validations,'locked_utc':datetime.now(timezone.utc).isoformat()})
    call('scripts.evaluate',['--checkpoint',checkpoint,'--manifest',f'outputs/v3-expanded/manifest-{selected}.json',
         '--split','test','--device','cuda','--output',OUT/'selected-test-native.json'],'selected-test-native')
    for label,cp in [('baseline',INITIAL),('selected',checkpoint)]:
        call('scripts.analysis.evaluate_transfer',['--checkpoint',cp,'--manifest','outputs/v3-expanded/manifest-128.json',
             '--split','test','--output',OUT/f'{label}-test-common128.json'],label+'-test-common128')
    call('scripts.export_model',['--checkpoint',checkpoint,'--manifest',f'outputs/v3-expanded/manifest-{selected}.json',
         '--output','artifacts/models/gpt-quality-v3','--name',f'GPT-L v3 ({selected} token)'],'export-selected')
    write_json(OUT/'progress.json',{'status':'completed','selected_context':selected,'updated_utc':datetime.now(timezone.utc).isoformat()})


if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():write_json(OUT/'failure.json',{'error':traceback.format_exc()})
        raise
