"""Paired, bounded language experiment with a mandatory exact-resume pilot."""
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
    args = parser.parse_args()
    config = read_json(args.config)
    assert config['train']['unlikelihood_weight'] > 0
    assert config['train']['max_steps'] > 20
    source = source_provenance(Path('.'), schema=2)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'design-lock.json', dict(time=datetime.now(timezone.utc).isoformat(),
        config=config, source=source, initialization_checkpoint_sha256=file_hash(args.init),
        manifest_sha256=file_hash(config['manifest']),
        arms=['mle-control', 'sequence-ul'],
        matching='Same parent, seed, data order, MLE updates and schedule; UL adds generated negatives and extra compute.',
        selection='Report best and last of both arms; no automatic promotion or test.',
        test_opened=False))

    def progress(stage, **details):
        write_json(args.output/'progress.json', dict(stage=stage,
            time=datetime.now(timezone.utc).isoformat(), **details))
        print(stage, details, flush=True)

    def command(label, argv):
        assert source_provenance(Path('.'), schema=2)['source_sha256'] == source['source_sha256']
        with (args.output/(label+'.log')).open('x') as log:
            subprocess.run([sys.executable, *map(str, argv)], stdout=log, stderr=subprocess.STDOUT, check=True)

    def train(label, cfg, stop=None, resume=False):
        path = args.output/(label+'-config.json')
        if not path.exists(): write_json(path, cfg)
        argv = ['-m', 'scripts.train_quality', '--config', path, '--init', args.init,
                '--run-dir', args.output/label]
        if stop is not None: argv += ['--stop-after-steps', stop]
        if resume: argv += ['--resume', args.output/label/'last.pt']
        command(label+('-resume' if resume else ''), argv)

    try:
        progress('pilot')
        pilot = deepcopy(config)
        pilot['train'].update(max_steps=20, eval_every=20, checkpoint_every=9)
        train('pilot-continuous', pilot)
        train('pilot-resumed', pilot, stop=9)
        train('pilot-resumed', pilot, resume=True)
        left, right = [load_checkpoint(args.output/label/'last.pt') for label in ('pilot-continuous', 'pilot-resumed')]
        events = [[json.loads(line) for line in (args.output/label/'metrics.jsonl').read_text().splitlines()]
                  for label in ('pilot-continuous', 'pilot-resumed')]
        checks = dict(model_bitwise_equal=equal(left['model'], right['model']),
            optimizer_bitwise_equal=equal(left['optimizer'], right['optimizer']),
            train_metrics_equal=[r['train'] for r in events[0]] == [r['train'] for r in events[1]],
            auxiliary_equal=[r.get('unlikelihood') for r in events[0]] == [r.get('unlikelihood') for r in events[1]],
            validation_equal=events[0][-1]['validation'] == events[1][-1]['validation'],
            nonzero_negatives=sum(r.get('unlikelihood', {}).get('negative_tokens', 0) for r in events[0]) > 0)
        write_json(args.output/'pilot-results.json', dict(checks=checks, runtime=left['runtime'], source=source))
        if not all(checks.values()): raise ValueError('Pilot failed')
        del left, right
        candidates = []
        for label in ('mle-control', 'sequence-ul'):
            cfg = deepcopy(config)
            if label == 'mle-control': cfg['train']['unlikelihood_weight'] = 0.0
            progress('training', arm=label)
            train(label, cfg)
            summary = read_json(args.output/label/'summary.json')
            assert summary['status'] == 'completed' and summary['state']['step'] == cfg['train']['max_steps']
            for choice in ('best', 'last'):
                checkpoint = args.output/label/(choice+'.pt')
                evaluation = args.output/f'{label}-{choice}-val.json'
                progress('validation', arm=label, choice=choice)
                command(f'{label}-{choice}-val', ['-m', 'scripts.evaluate', '--checkpoint', checkpoint,
                    '--manifest', config['manifest'], '--split', 'val', '--batch-size', cfg['train']['batch_size'],
                    '--device', cfg['train']['device'], '--output', evaluation])
                result = read_json(evaluation)
                expected = summary['state']['best_val_loss'] if choice == 'best' else summary['last_validation']['mean_nll']
                assert abs(result['mean_nll'] - expected) <= 1e-6
                candidates.append(dict(label=f'{label}-{choice}', checkpoint=str(checkpoint),
                    sha256=file_hash(checkpoint), mean_nll=result['mean_nll'], perplexity=result['perplexity']))
            write_json(args.output/'validation-candidates.json', candidates)
        progress('completed_needs_review', test_opened=False)
    except Exception:
        write_json(args.output/'failure.json', dict(time=datetime.now(timezone.utc).isoformat(), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__': main()
