"""Bounded continuation pretraining with exact-resume pilot and validation only."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback

from scripts.cuda_acceptance import equal
from train.checkpoint import load_checkpoint
from train.common import file_hash, read_json, source_provenance, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--init', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rates', type=float, nargs='+', required=True)
    args = parser.parse_args()
    if any(rate <= 0 for rate in args.rates): raise ValueError('Rates must be positive')
    config = read_json(args.config)
    config.setdefault('source_hash_schema', 2)
    source = source_provenance(Path('.'), schema=config['source_hash_schema'])
    manifest = read_json(config['manifest'])
    expected = config['train']['epochs'] * manifest['split']['files']['train']['expected_targets_with_eos']
    if config['train'].get('max_steps') is not None:
        raise ValueError('Full study must use complete epochs')
    args.output.mkdir(parents=True, exist_ok=False)
    design = dict(time=datetime.now(timezone.utc).isoformat(), source=source, config=config,
        manifest_sha256=file_hash(config['manifest']), initialization_checkpoint_sha256=file_hash(args.init),
        rates=args.rates, targets_per_phase=expected, planned_total_targets=expected*len(args.rates),
        selection='Minimum validation NLL over best/last checkpoints; each next phase starts from best validation candidate so far.',
        test_policy='No test, export, or product acceptance in this controller. Independent review required.',
        scope='Language modeling on additional project Wikipedia; instruction quality must be evaluated separately.')
    write_json(args.output/'design-lock.json', design)

    def progress(stage, **details):
        write_json(args.output/'progress.json', dict(stage=stage, time=datetime.now(timezone.utc).isoformat(), **details))
        print(stage, details, flush=True)

    def command(label, argv):
        if source_provenance(Path('.'), schema=config['source_hash_schema'])['source_sha256'] != source['source_sha256']:
            raise ValueError('Frozen source changed')
        with (args.output/(label+'.log')).open('x') as log:
            subprocess.run([sys.executable, *map(str, argv)], stdout=log, stderr=subprocess.STDOUT, check=True)

    def train(label, cfg, parent, stop=None, resume=False):
        path = args.output/(label+'-config.json')
        if not path.exists(): write_json(path, cfg)
        argv = ['-m','scripts.train_quality','--config',path,'--init',parent,'--run-dir',args.output/label]
        if stop is not None: argv += ['--stop-after-steps',stop]
        if resume: argv += ['--resume',args.output/label/'last.pt']
        command(label+('-resume' if resume else ''),argv)

    try:
        progress('pilot')
        pilot = deepcopy(config)
        pilot['train'].update(max_steps=20, eval_every=20, checkpoint_every=8)
        train('pilot-continuous',pilot,args.init,20)
        train('pilot-resumed',pilot,args.init,8)
        train('pilot-resumed',pilot,args.init,20,True)
        left,right = [load_checkpoint(args.output/label/'last.pt') for label in ('pilot-continuous','pilot-resumed')]
        events = [[json.loads(line) for line in (args.output/label/'metrics.jsonl').read_text().splitlines()]
                  for label in ('pilot-continuous','pilot-resumed')]
        checks = dict(model_bitwise_equal=equal(left['model'],right['model']),
            optimizer_bitwise_equal=equal(left['optimizer'],right['optimizer']),
            train_metrics_equal=[r['train'] for r in events[0]] == [r['train'] for r in events[1]],
            validation_equal=events[0][-1]['validation'] == events[1][-1]['validation'])
        write_json(args.output/'pilot-results.json',dict(checks=checks,runtime=left['runtime'],source=source))
        if not all(checks.values()): raise ValueError('Pilot resume differs')
        del left,right
        progress('baseline_validation')
        command('baseline-validation',['-m','scripts.evaluate_transfer','--checkpoint',args.init,
            '--manifest',config['manifest'],'--split','val',
            '--output',args.output/'baseline-validation.json'])
        candidates = []
        parent = args.init
        for number,rate in enumerate(args.rates,1):
            label = f'phase-{number}'
            cfg = deepcopy(config)
            cfg['train'].update(learning_rate=rate, seed=config['train']['seed']+number-1)
            progress('training',run=label,parent=str(parent),learning_rate=rate)
            train(label,cfg,parent)
            summary = read_json(args.output/label/'summary.json')
            if summary['status'] != 'completed' or summary['state']['tokens_seen'] != expected:
                raise ValueError('Incomplete phase or target budget differs')
            for choice in ('best','last'):
                checkpoint = args.output/label/(choice+'.pt')
                evaluation = args.output/f'{label}-{choice}-val.json'
                progress('validation',run=label,checkpoint=choice)
                command(f'{label}-{choice}-val',['-m','scripts.evaluate','--checkpoint',checkpoint,
                    '--manifest',config['manifest'],'--split','val','--batch-size',cfg['train']['batch_size'],
                    '--device','cuda','--output',evaluation])
                result = read_json(evaluation)
                expected_loss = summary['state']['best_val_loss'] if choice=='best' else summary['last_validation']['mean_nll']
                if abs(result['mean_nll']-expected_loss)>1e-6:
                    raise ValueError('Validation recomputation differs from trainer')
                candidates.append(dict(label=f'{label}-{choice}',checkpoint=str(checkpoint),sha256=file_hash(checkpoint),
                    mean_nll=result['mean_nll'],perplexity=result['perplexity'],evaluation=str(evaluation)))
            selected = min(candidates,key=lambda r:r['mean_nll'])
            write_json(args.output/'validation-candidates.json',candidates)
            parent = Path(selected['checkpoint'])
        progress('validation_study_finished_needs_review',selected=selected['label'],mean_nll=selected['mean_nll'],test_opened=False)
    except Exception:
        write_json(args.output/'failure.json',dict(time=datetime.now(timezone.utc).isoformat(),traceback=traceback.format_exc()))
        raise


if __name__ == '__main__': main()
