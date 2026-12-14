"""Re-score inference bundles on CPU FP32 against the saved CUDA scores of their checkpoints.

Each ``--reference NAME=PATH`` names a bundle in ``--models-dir`` and the
``scripts.analysis.heldout_nll`` result of the checkpoint it was exported from. The
bundle must come from that checkpoint and the dataset manifest must be the one
the bundle records. Every requested split is scored in full; a split passes when
the target count matches and the mean NLL differs by at most ``--tolerance``.
Use validation splits only: the check proves the exported weights reproduce the
saved scores, it does not evaluate the models.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from evaluate.metrics import evaluate
from inference.engine import InferenceEngine


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root, output, references, splits, *, models_dir='artifacts/models', tolerance=1e-5, batch_size=32):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError('Use a new verification output directory')
    if any(split.startswith('test') for split in splits):
        raise ValueError('Bundle checks use validation splits only')
    output.mkdir(parents=True)
    results = []
    for name, reference in references.items():
        expected = json.loads(Path(reference).read_text(encoding='utf-8'))
        engine = InferenceEngine(root / models_dir / name, device='cpu', use_kv_cache=False)
        if expected['checkpoint_sha256'] != engine.info['checkpoint_sha256']:
            raise ValueError(f'{name}: the reference scores another checkpoint')
        manifest = engine.info['source']['manifest_path']
        if (
            sha256(root / manifest) != engine.info['files']['manifest.json']
            or expected['manifest_sha256'] != engine.info['files']['manifest.json']
        ):
            raise ValueError(f'{name}: dataset manifest differs')
        for split in splits:
            data = NextTokenDataset(split, root, manifest_path=manifest)
            start = time.perf_counter()
            scores = evaluate(
                engine.model, build_dataloader(data, batch_size), device='cpu', expected_targets=data.target_count
            )
            saved = expected['metrics'][split]
            error = abs(scores['mean_nll'] - saved['mean_nll'])
            result = {
                'model': name,
                'split': split,
                'scores': scores,
                'expected': saved,
                'checkpoint_sha256': engine.info['checkpoint_sha256'],
                'weights_sha256': engine.info['files']['model.pt'],
                'reference_sha256': sha256(reference),
                'seconds': time.perf_counter() - start,
                'absolute_nll_error': error,
                'absolute_nll_tolerance': tolerance,
                'passed': error <= tolerance and scores['n_scored_tokens'] == saved['n_scored_tokens'],
            }
            results.append(result)
            print(
                name,
                split,
                'NLL error',
                error,
                'targets',
                scores['n_scored_tokens'],
                'passed',
                result['passed'],
                flush=True,
            )
            if not result['passed']:
                raise ValueError(f'{name} {split}: exported bundle does not reproduce the saved score')
        del engine
    record = {
        'passed': True,
        'models': len(references),
        'splits': list(splits),
        'scope': f'Fresh CPU FP32 scores from inference bundles, tolerance {tolerance:g} absolute mean NLL '
        'vs the saved CUDA FP32 score of the same checkpoint. Validation only.',
        'results': results,
    }
    (output / 'verification.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--models-dir', default='artifacts/models')
    parser.add_argument('--reference', action='append', required=True, metavar='NAME=PATH')
    parser.add_argument('--splits', nargs='+', default=['val'])
    parser.add_argument('--tolerance', type=float, default=1e-5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    references = dict(item.split('=', 1) for item in args.reference)
    verify(args.root, args.output, references, args.splits, models_dir=args.models_dir, tolerance=args.tolerance)


if __name__ == '__main__':
    main()
