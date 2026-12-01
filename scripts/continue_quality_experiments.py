"""Validation-driven extension, locked before the first expanded test evaluation.

Run this file outside the frozen training source tree to preserve resume provenance.
"""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from train.common import file_hash, read_json, source_provenance, write_json

OUT=Path('runs/quality-v3-extended-r2')
FIRST=Path('runs/quality-v3')
INITIAL=Path('runs/5090-v2/gpt_large-seed42/best.pt')


def call(module,args,label):
    write_json(OUT/'progress.json',{'status':'running','operation':label,'updated_utc':datetime.now(timezone.utc).isoformat()})
    with (OUT/(label+'.log')).open('w') as log:
        subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True,stdout=log,stderr=subprocess.STDOUT)
    print(label,'complete',flush=True)


def validate(folder,context,label):
    summary=read_json(folder/'summary.json')
    expected=2*read_json(f'outputs/v3-expanded/manifest-{context}.json')['split']['files']['train']['expected_targets_with_eos']
    assert summary['status']=='completed' and summary['state']['tokens_seen']==expected
    evaluation=folder/'validation-matched-batch.json'
    call('scripts.evaluate',['--checkpoint',folder/'best.pt','--manifest',f'outputs/v3-expanded/manifest-{context}.json',
         '--split','val','--batch-size',32 if context==128 else 16,'--device','cuda','--output',evaluation],label)
    result=read_json(evaluation)
    delta=abs(result['mean_nll']-summary['state']['best_val_loss'])
    assert math.isclose(result['mean_nll'],summary['state']['best_val_loss'],rel_tol=0,abs_tol=1e-6)
    write_json(folder/'validation-reload-check.json',{'absolute_nll_difference':delta,'tolerance':1e-6,
        'batch_size':32 if context==128 else 16,'checkpoint_sha256':result['checkpoint_sha256']})
    return result


def main():
    assert not (FIRST/'selection-lock.json').exists(),'Original test selection already opened'
    assert not list(FIRST.glob('*test*.json')),'Test must remain unopened before extension design'
    OUT.mkdir(parents=True,exist_ok=False);(OUT/'configs').mkdir()
    design={'locked_utc':datetime.now(timezone.utc).isoformat(),'source':source_provenance(Path('.')),
            'supersedes':'quality-v3-extended stopped on overly strict exact scalar equality after batch16 versus train32; no test was opened',
            'supervisor_sha256':file_hash(__file__),'reason':'Validation still improving substantially after first epoch',
            'starting_plan':read_json(FIRST/'design-lock.json'),
            'selection':'Compare context128/256 after two epochs; continue minimum native validation NLL candidate',
            'extension':'Up to three further two-epoch phases, warmstart preceding validation-best weights; fresh optimizer each phase',
            'learning_rates':[0.000075,0.00005,0.00003],
            'stop_rule':'Stop after a phase improves validation perplexity by less than 1 percent, or after three phases',
            'final_selection':'Minimum validation NLL across completed candidates/phases; hash lock before any v3 test',
            'no_test_opened':True}
    write_json(OUT/'design-lock.json',design)
    write_json(OUT/'progress.json',{'status':'waiting','operation':'existing-context128-training'})
    while not (FIRST/'context-128/summary.json').exists():time.sleep(5)
    # The original supervisor was deliberately SIGSTOP'd while its training child ran.
    pid=9799
    proc=Path(f'/proc/{pid}')
    if proc.exists():
        assert b'scripts.run_quality_experiments' in (proc/'cmdline').read_bytes()
        status=(proc/'status').read_text()
        assert '\nState:\tT' in status,status
        os.kill(pid,signal.SIGKILL)
    assert all(read_json(FIRST/'pilot-check.json').values())
    validations=[]
    first=FIRST/'context-128'
    result=validate(first,128,'validation-128')
    validations.append({'folder':first.as_posix(),'context':128,'phase':1,'validation':result})
    second=OUT/'context-256'
    call('scripts.train_quality',['--config',FIRST/'configs/train-256.json','--init',INITIAL,'--run-dir',second],'train-256')
    result=validate(second,256,'validation-256')
    validations.append({'folder':second.as_posix(),'context':256,'phase':1,'validation':result})
    best=min(validations,key=lambda r:r['validation']['mean_nll'])
    for phase,lr in enumerate(design['learning_rates'],2):
        previous=best
        context=best['context'];checkpoint=Path(best['folder'])/'best.pt'
        config=read_json(FIRST/f'configs/train-{context}.json')
        config['train'].update(learning_rate=lr,seed=2025+phase)
        config['purpose']=f'validation_selected_quality_phase_{phase}'
        configpath=OUT/f'configs/phase-{phase}.json';write_json(configpath,config)
        folder=OUT/f'phase-{phase}-context-{context}'
        write_json(OUT/f'phase-{phase}-lock.json',{'before_test':True,'initial_checkpoint_sha256':file_hash(checkpoint),
            'config':config,'previous_validation_perplexity':previous['validation']['perplexity'],
            'locked_utc':datetime.now(timezone.utc).isoformat()})
        call('scripts.train_quality',['--config',configpath,'--init',checkpoint,'--run-dir',folder],f'train-phase-{phase}')
        result=validate(folder,context,f'validation-phase-{phase}')
        candidate={'folder':folder.as_posix(),'context':context,'phase':phase,'validation':result}
        validations.append(candidate)
        best=min(validations,key=lambda r:r['validation']['mean_nll'])
        improvement=1-result['perplexity']/previous['validation']['perplexity']
        write_json(OUT/f'phase-{phase}-decision.json',{'relative_validation_ppl_improvement':improvement,
            'stop':improvement<0.01,'best':best})
        if improvement<0.01:break
    checkpoint=Path(best['folder'])/'best.pt';context=best['context']
    write_json(OUT/'selection-lock.json',{'selected':best,'checkpoint_sha256':file_hash(checkpoint),
        'candidates':validations,'locked_utc':datetime.now(timezone.utc).isoformat(),'test_not_previously_opened':True})
    call('scripts.evaluate',['--checkpoint',checkpoint,'--manifest',f'outputs/v3-expanded/manifest-{context}.json',
         '--split','test','--device','cuda','--output',OUT/'selected-test-native.json'],'selected-test-native')
    for label,cp in [('baseline',INITIAL),('selected',checkpoint)]:
        call('scripts.evaluate_transfer',['--checkpoint',cp,'--manifest','outputs/v3-expanded/manifest-128.json',
             '--split','test','--output',OUT/f'{label}-test-common128.json'],label+'-test-common128')
    call('scripts.export_model',['--checkpoint',checkpoint,'--manifest',f'outputs/v3-expanded/manifest-{context}.json',
         '--output','artifacts/models/gpt-quality-v3','--name',f'GPT-L v3 ({context} token)'],'export-selected')
    write_json(OUT/'progress.json',{'status':'completed','selected':best,'updated_utc':datetime.now(timezone.utc).isoformat()})


if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():write_json(OUT/'failure.json',{'error':traceback.format_exc()})
        raise
