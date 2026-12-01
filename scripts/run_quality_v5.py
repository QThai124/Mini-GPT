"""Run a frozen pilot and a bounded validation study; never declare product quality."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback
import torch

from scripts.cuda_acceptance import equal
from train.checkpoint import load_checkpoint
from train.common import file_hash, read_json, source_provenance, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/quality_v5.json'))
    parser.add_argument('--output', type=Path, default=Path('runs/quality-v5a'))
    parser.add_argument('--rates', type=float, nargs='+', default=[.0003, .0001, .00005])
    parser.add_argument('--baseline-tokenizer', type=Path)
    args = parser.parse_args()
    out = args.output; out.mkdir(parents=True, exist_ok=False)
    base = read_json(args.config); manifest = Path(base['manifest'])
    base.setdefault('source_hash_schema', 2)
    source = source_provenance(Path('.'), schema=base['source_hash_schema'])
    def now():
        return datetime.now(timezone.utc).isoformat()
    write_json(out/'design-lock.json', dict(created=now(), source=source, config=base, rates=args.rates,
        initialization_checkpoint_sha256=file_hash(args.init), manifest_sha256=file_hash(manifest),
        selection='Per-task mean in manifest; review validation failures before selecting final test checkpoint',
        test_policy='This study does not open test. A separate immutable selection lock is required.',
        purpose='First v5 validation study; failing gates triggers diagnosis and revised training, not a quality declaration'))

    def progress(stage, **details):
        write_json(out/'progress.json', dict(stage=stage, time=now(), **details))
        print(stage, details, flush=True)

    def command(label, argv):
        if source_provenance(Path('.'), schema=base['source_hash_schema'])['source_sha256'] != source['source_sha256']:
            raise ValueError('Frozen source changed')
        with (out/(label+'.log')).open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, *map(str, argv)], stdout=log, stderr=subprocess.STDOUT, check=True)

    def train(label, config, initial, stop=None, resume=False):
        path = out/(label+'-config.json')
        if not path.exists():
            write_json(path, config)
        argv = ['-m', 'scripts.train_instruction', '--config', path, '--init', initial, '--run-dir', out/label]
        if stop:
            argv += ['--stop-after-steps', stop]
        if resume:
            argv += ['--resume', out/label/'last.pt']
        command(label + ('-resume' if resume else ''), argv)

    def evaluate(label, checkpoint, baseline=False):
        path = out/(label+'-val.json')
        argv = ['-m', 'scripts.evaluate_quality_v5', '--checkpoint', checkpoint, '--manifest', manifest, '--output', path]
        if baseline and args.baseline_tokenizer:
            argv += ['--checkpoint-tokenizer', args.baseline_tokenizer]
        command(label+'-val', argv)
        record = read_json(path)
        return dict(label=label, checkpoint=str(checkpoint), sha256=file_hash(checkpoint), score=record['selection_score'],
                    summaries=record['summaries'], evaluation=str(path))
    try:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        progress('pilot')
        pilot = deepcopy(base)
        pilot['train'].update(max_steps=20, eval_every=20, checkpoint_every=8)
        train('pilot-continuous', pilot, args.init, stop=20)
        train('pilot-resumed', pilot, args.init, stop=8)
        train('pilot-resumed', pilot, args.init, stop=20, resume=True)
        left, right = [load_checkpoint(out/name/'last.pt') for name in ('pilot-continuous', 'pilot-resumed')]
        events = [[json.loads(line) for line in (out/name/'metrics.jsonl').read_text().splitlines()]
                  for name in ('pilot-continuous', 'pilot-resumed')]
        checks = dict(model_bitwise_equal=equal(left['model'], right['model']), optimizer_bitwise_equal=equal(left['optimizer'], right['optimizer']),
                      train_metrics_equal=[r['train'] for r in events[0]] == [r['train'] for r in events[1]],
                      validation_equal=events[0][-1]['validation'] == events[1][-1]['validation'])
        write_json(out/'pilot-results.json', dict(checks=checks, runtime=left['runtime'], source=source))
        if not all(checks.values()):
            raise ValueError('Pilot resume mismatch')
        del left, right
        progress('baseline_validation')
        baseline = evaluate('baseline-parent', args.init, baseline=True)
        write_json(out/'baseline.json', baseline)
        candidates = []
        initial = args.init
        for phase, lr in enumerate(args.rates, 1):
            label = f'phase-{phase}'
            cfg = deepcopy(base); cfg['train'].update(learning_rate=lr, seed=8100+phase)
            progress('training', run=label, parent=str(initial), learning_rate=lr)
            train(label, cfg, initial)
            for choice in ('best', 'last'):
                progress('validation_generation', run=label, checkpoint=choice)
                candidates.append(evaluate(label+'-'+choice, out/label/(choice+'.pt')))
            selected = max(candidates, key=lambda r: r['score'])
            write_json(out/'validation-candidates.json', candidates)
            initial = Path(selected['checkpoint'])
        progress('validation_study_finished_needs_review', selected=selected['label'], score=selected['score'], test_opened=False)
    except Exception:
        write_json(out/'failure.json', dict(time=now(), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
