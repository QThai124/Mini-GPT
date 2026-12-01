"""Continue validation-only phases until improvement becomes small, then unlock test.

This operational controller lives outside the frozen training source tree.
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from train.common import file_hash, read_json, source_provenance, write_json

OUT=Path('runs/quality-v3-plateau')
PREVIOUS=Path('runs/quality-v3-extended-r2')
FIRST=Path('runs/quality-v3')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--takeover-pid',type=int,required=True)
    parser.add_argument('--controller',type=Path,required=True)
    parser.add_argument('--initial-checkpoint',type=Path,required=True)
    args=parser.parse_args()
    assert not (PREVIOUS/'selection-lock.json').exists()
    assert not list(PREVIOUS.glob('*test*.json'))
    OUT.mkdir(parents=True,exist_ok=False);(OUT/'configs').mkdir()
    spec=importlib.util.spec_from_file_location('frozen_quality_controller',args.controller)
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner);runner.OUT=OUT
    learning_rates={4:0.00003,5:0.00002,6:0.000015,7:0.00001,8:0.000005}
    write_json(OUT/'design-lock.json',{'locked_utc':datetime.now(timezone.utc).isoformat(),
        'source':source_provenance(Path('.')),'controller_sha256':file_hash(__file__),
        'previous_controller_sha256':file_hash(args.controller),'previous_design':read_json(PREVIOUS/'design-lock.json'),
        'reason':'Phase2 validation PPL improved another 15.108 percent; an eight-epoch cap could stop substantial progress',
        'phase_learning_rates':learning_rates,'epochs_per_phase':2,'stop_if_relative_val_ppl_improvement_below':0.01,
        'maximum_total_epochs_on_selected_branch':16,'fresh_optimizer_each_phase':True,
        'final_selection':'minimum native-context validation NLL among all completed phases and both original contexts',
        'test_not_previously_opened':True})
    write_json(OUT/'progress.json',{'status':'waiting','operation':'existing-phase3-training'})
    pending=PREVIOUS/'phase-3-context-256'
    deadline=time.monotonic()+3600
    while not (pending/'summary.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Existing phase did not finish within one hour')
        time.sleep(5)
    proc=Path(f'/proc/{args.takeover_pid}')
    if proc.exists():
        assert b'continue_quality_experiments.py' in (proc/'cmdline').read_bytes()
        assert '\nState:\tT' in (proc/'status').read_text()
        for child in (proc/f'task/{args.takeover_pid}/children').read_text().split():
            child_proc=Path('/proc')/child
            while child_proc.exists() and '\nState:\tZ' not in (child_proc/'status').read_text():time.sleep(1)
        os.kill(args.takeover_pid,signal.SIGKILL)
    candidates=[]
    for folder,context,phase in [(FIRST/'context-128',128,1),(PREVIOUS/'context-256',256,1),
                                  (PREVIOUS/'phase-2-context-256',256,2)]:
        candidates.append({'folder':folder.as_posix(),'context':context,'phase':phase,
                           'validation':read_json(folder/'validation-matched-batch.json')})
    previous_best=min(candidates,key=lambda r:r['validation']['mean_nll'])
    result=runner.validate(pending,256,'validation-phase-3')
    candidates.append({'folder':pending.as_posix(),'context':256,'phase':3,'validation':result})
    best=min(candidates,key=lambda r:r['validation']['mean_nll'])
    improvement=1-result['perplexity']/previous_best['validation']['perplexity']
    write_json(OUT/'phase-3-decision.json',{'relative_validation_ppl_improvement':improvement,'stop':improvement<0.01,'best':best})
    for phase,lr in learning_rates.items():
        if improvement<0.01:break
        previous_best=best;context=best['context'];checkpoint=Path(best['folder'])/'best.pt'
        config=read_json(FIRST/f'configs/train-{context}.json')
        config['train'].update(learning_rate=lr,seed=2025+phase)
        config['purpose']=f'validation_selected_quality_phase_{phase}'
        configpath=OUT/f'configs/phase-{phase}.json';write_json(configpath,config)
        folder=OUT/f'phase-{phase}-context-{context}'
        write_json(OUT/f'phase-{phase}-lock.json',{'locked_utc':datetime.now(timezone.utc).isoformat(),
            'initial_checkpoint_sha256':file_hash(checkpoint),'config':config,'test_not_opened':True})
        runner.call('scripts.train_quality',['--config',configpath,'--init',checkpoint,'--run-dir',folder],f'train-phase-{phase}')
        result=runner.validate(folder,context,f'validation-phase-{phase}')
        candidates.append({'folder':folder.as_posix(),'context':context,'phase':phase,'validation':result})
        best=min(candidates,key=lambda r:r['validation']['mean_nll'])
        improvement=1-result['perplexity']/previous_best['validation']['perplexity']
        write_json(OUT/f'phase-{phase}-decision.json',{'relative_validation_ppl_improvement':improvement,'stop':improvement<0.01,'best':best})
    checkpoint=Path(best['folder'])/'best.pt';context=best['context']
    reason='validation_improvement_below_one_percent' if improvement<0.01 else 'sixteen_epoch_cap'
    write_json(OUT/'selection-lock.json',{'selected':best,'checkpoint_sha256':file_hash(checkpoint),
        'candidates':candidates,'locked_utc':datetime.now(timezone.utc).isoformat(),
        'test_not_previously_opened':True,'stop_reason':reason})
    runner.call('scripts.evaluate',['--checkpoint',checkpoint,'--manifest',f'outputs/v3-expanded/manifest-{context}.json',
                '--split','test','--device','cuda','--output',OUT/'selected-test-native.json'],'selected-test-native')
    for label,cp in [('baseline',args.initial_checkpoint),('selected',checkpoint)]:
        runner.call('scripts.evaluate_transfer',['--checkpoint',cp,'--manifest','outputs/v3-expanded/manifest-128.json',
                     '--split','test','--output',OUT/f'{label}-test-common128.json'],label+'-test-common128')
    runner.call('scripts.export_model',['--checkpoint',checkpoint,'--manifest',f'outputs/v3-expanded/manifest-{context}.json',
                '--output','artifacts/models/gpt-quality-v3','--name',f'GPT-L v3 ({context} token)'],'export-selected')
    write_json(OUT/'progress.json',{'status':'completed','selected':best,'stop_reason':reason,
                                  'updated_utc':datetime.now(timezone.utc).isoformat()})


if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():write_json(OUT/'failure.json',{'error':traceback.format_exc()})
        raise
