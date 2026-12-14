"""Locked instruction pilots, validation selection, and one final test pass."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback

import torch

from scripts.training.cuda_acceptance import equal
from train.checkpoint import load_checkpoint
from train.common import file_hash, read_json, source_provenance, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--baseline-label', default='baseline-v3')
    p.add_argument('--config', type=Path, default=Path('configs/experiments/instruction_v4.json'))
    p.add_argument('--initial-rates', type=float, nargs='+', default=[0.0003, 0.0001])
    p.add_argument('--continuation-rates', type=float, nargs='+', default=[0.00005, 0.00002, 0.00001])
    p.add_argument('--seed-base', type=int, default=3101)
    p.add_argument('--output', type=Path, default=Path('runs/instruction-v4'))
    p.add_argument(
        '--no-test',
        action='store_true',
        help='Stop after the selection lock: no test generation and no export, for comparisons whose test is opened later',
    )
    a = p.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    base = read_json(a.config)
    manifest = Path(base['manifest'])
    source = source_provenance(Path('.'))
    initial_hash = file_hash(a.init)
    baseline_path = a.baseline or a.init
    baseline_hash = file_hash(baseline_path)
    design = {
        'created': datetime.now(timezone.utc).isoformat(),
        'source': source,
        'manifest_path': str(manifest),
        'manifest_sha256': file_hash(manifest),
        'initialization_checkpoint_sha256': initial_hash,
        'baseline_checkpoint_sha256': baseline_hash,
        'baseline_label': a.baseline_label,
        'initial_learning_rates': a.initial_rates,
        'epochs_per_run': base['train']['epochs'],
        'continuation_learning_rates': a.continuation_rates,
        'seed_base': a.seed_base,
        'stop_absolute_validation_score_gain_below': 0.005,
        'selection': 'Mean of known-fact held-out-question F1 and held-out-article reading F1; evaluate best-NLL and last checkpoints',
        'promotion': f'Known-fact F1 improves >=0.02 over {a.baseline_label} and reading F1 does not regress >0.005',
        'test_policy': (
            'No test in this run; test is opened separately after every compared checkpoint is locked'
            if a.no_test
            else 'Do not generate test until final checkpoint hashes are locked; baseline and final only'
        ),
        'limits': 'Template-derived definitions; lexical overlap is not factual accuracy. Known facts are in training.',
    }
    write_json(out / 'design-lock.json', design)

    def progress(stage, **details):
        write_json(out / 'progress.json', {'stage': stage, 'time': datetime.now(timezone.utc).isoformat(), **details})
        print(stage, details, flush=True)

    def command(label, argv):
        if source_provenance(Path('.'))['source_sha256'] != source['source_sha256']:
            raise ValueError('Frozen source changed')
        with (out / (label + '.log')).open('w', encoding='utf-8') as stream:
            subprocess.run([sys.executable, *map(str, argv)], check=True, stdout=stream, stderr=subprocess.STDOUT)

    def train(label, cfg, init, *, stop=None, resume=False):
        config = out / (label + '-config.json')
        if not config.exists():
            write_json(config, cfg)
        argv = [
            '-m',
            'scripts.training.train_instruction',
            '--config',
            config,
            '--init',
            init,
            '--run-dir',
            out / label,
        ]
        if stop:
            argv += ['--stop-after-steps', stop]
        if resume:
            argv += ['--resume', out / label / 'last.pt']
        command(label + ('-resume' if resume else ''), argv)

    def evaluate(label, checkpoint, split='val'):
        path = out / (label + '-' + split + '.json')
        argv = [
            '-m',
            'scripts.analysis.evaluate_instruction',
            '--checkpoint',
            checkpoint,
            '--manifest',
            manifest,
            '--split',
            split,
            '--device',
            'cuda',
            '--output',
            path,
        ]
        if split == 'test':
            argv += ['--selection-lock', out / 'selection-lock.json']
        command(label + '-' + split, argv)
        result = read_json(path)
        return {
            'label': label,
            'checkpoint': str(checkpoint),
            'sha256': file_hash(checkpoint),
            'score': result['selection_score'],
            'summaries': result['summaries'],
            'evaluation': str(path),
        }

    try:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        progress('pilot')
        pilot = deepcopy(base)
        pilot['train'].update(max_steps=20, eval_every=20, checkpoint_every=8)
        train('pilot-continuous', pilot, a.init, stop=20)
        train('pilot-resumed', pilot, a.init, stop=8)
        train('pilot-resumed', pilot, a.init, stop=20, resume=True)
        left = load_checkpoint(out / 'pilot-continuous/last.pt')
        right = load_checkpoint(out / 'pilot-resumed/last.pt')
        events = [
            [json.loads(line) for line in (out / name / 'metrics.jsonl').read_text().splitlines()]
            for name in ('pilot-continuous', 'pilot-resumed')
        ]
        pilot_result = {
            'model_bitwise_equal': equal(left['model'], right['model']),
            'optimizer_bitwise_equal': equal(left['optimizer'], right['optimizer']),
            'train_metrics_equal': [r['train'] for r in events[0]] == [r['train'] for r in events[1]],
            'validation_equal': events[0][-1]['validation'] == events[1][-1]['validation'],
            'source_sha256': source['source_sha256'],
            'runtime': left['runtime'],
        }
        assert all(
            pilot_result[k]
            for k in ('model_bitwise_equal', 'optimizer_bitwise_equal', 'train_metrics_equal', 'validation_equal')
        )
        write_json(out / 'pilot-results.json', pilot_result)
        del left, right
        progress('baseline_validation')
        baseline = evaluate(a.baseline_label, baseline_path)
        candidates = []
        for i, lr in enumerate(design['initial_learning_rates']):
            label = f'candidate-{i + 1}'
            cfg = deepcopy(base)
            cfg['train'].update(learning_rate=lr, seed=a.seed_base + i)
            progress('training', run=label, learning_rate=lr)
            train(label, cfg, a.init)
            for choice in ('best', 'last'):
                progress('validation_generation', run=label, checkpoint=choice)
                candidates.append(evaluate(label + '-' + choice, out / label / (choice + '.pt')))
            write_json(out / 'validation-candidates.json', candidates)
        rank = lambda r: (r['score'], r['summaries']['known']['token_f1'], r['label'])
        selected = max(candidates, key=rank)
        reason = 'continuation_budget_complete'
        for phase, lr in enumerate(design['continuation_learning_rates'], start=2):
            if selected['score'] - baseline['score'] < 0.005:
                reason = 'no_useful_initial_validation_improvement'
                break
            previous = selected
            label = f'phase-{phase}'
            cfg = deepcopy(base)
            cfg['train'].update(learning_rate=lr, seed=a.seed_base + phase)
            progress('training', run=label, learning_rate=lr, parent=previous['checkpoint'])
            train(label, cfg, Path(previous['checkpoint']))
            for choice in ('best', 'last'):
                progress('validation_generation', run=label, checkpoint=choice)
                candidates.append(evaluate(label + '-' + choice, out / label / (choice + '.pt')))
            write_json(out / 'validation-candidates.json', candidates)
            selected = max(candidates, key=rank)
            gain = selected['score'] - previous['score']
            write_json(out / (label + '-decision.json'), {'previous': previous, 'selected': selected, 'gain': gain})
            if gain < 0.005:
                reason = 'validation_score_gain_below_0.005'
                break
        promoted = (
            selected['summaries']['known']['token_f1'] >= baseline['summaries']['known']['token_f1'] + 0.02
            and selected['summaries']['reading']['token_f1'] >= baseline['summaries']['reading']['token_f1'] - 0.005
        )
        lock = {
            'created': datetime.now(timezone.utc).isoformat(),
            'source': source,
            'manifest_sha256': file_hash(manifest),
            'selected': selected,
            'baseline': baseline,
            'test_checkpoint_sha256': [selected['sha256'], baseline_hash],
            'stop_reason': reason,
            'validation_promotion_passed': promoted,
            'selection_without_test': True,
        }
        write_json(out / 'selection-lock.json', lock)
        if a.no_test:
            progress(
                'completed',
                selected=selected['label'],
                stop_reason=reason,
                validation_promotion_passed=promoted,
                test='not run',
            )
            return
        progress('final_test', selected=selected['label'])
        evaluate(a.baseline_label, baseline_path, 'test')
        evaluate('selected', Path(selected['checkpoint']), 'test')
        if promoted:
            command(
                'export',
                [
                    '-m',
                    'scripts.export_model',
                    '--checkpoint',
                    selected['checkpoint'],
                    '--manifest',
                    manifest,
                    '--output',
                    'artifacts/models/gpt-instruction-v4',
                    '--name',
                    'Mini-GPT v4 — định nghĩa và đọc đoạn',
                ],
            )
        progress('completed', selected=selected['label'], stop_reason=reason, validation_promotion_passed=promoted)
    except Exception:
        write_json(
            out / 'failure.json', {'time': datetime.now(timezone.utc).isoformat(), 'traceback': traceback.format_exc()}
        )
        raise


if __name__ == '__main__':
    main()
