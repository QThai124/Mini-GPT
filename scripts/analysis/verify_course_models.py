"""Re-evaluate exported course bundles on validation, never on held-out test."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from evaluate.metrics import evaluate
from inference.engine import InferenceEngine

MODELS = {
    'lstm-v2': 'lstm',
    'gpt-small-v2': 'gpt_small',
    'gpt-medium-v2': 'gpt_medium',
    'gpt-large-v2': 'gpt_large',
    'gpt-quality-v3': None,
}


def reference_path(root, name, stem, reference_dir=None):
    if reference_dir is not None:
        candidates = [Path(reference_dir) / (name + '.json')]
    elif stem is not None:
        candidates = [Path(root) / f'outputs/multiseed-5090/{stem}-seed42/validation.json']
    else:
        suffix = Path('runs/quality-v3-plateau/phase-8-context-256/validation-matched-batch.json')
        candidates = [Path(root) / suffix, Path(root) / 'outputs/quality-v3/evidence' / suffix]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f'Validation reference missing for {name}: {candidates}')


def run(root, output, reference_dir=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError('Use a new validation output directory')
    output.mkdir(parents=True)
    (output / 'expected').mkdir()
    results = []
    for name, stem in MODELS.items():
        reference = reference_path(root, name, stem, reference_dir)
        expected = json.loads(reference.read_text(encoding='utf-8'))
        (output / 'expected' / (name + '.json')).write_bytes(reference.read_bytes())
        engine = InferenceEngine(root / 'artifacts/models' / name, device='cpu', use_kv_cache=False)
        if expected['checkpoint_sha256'] != engine.info['checkpoint_sha256']:
            raise ValueError('Reference checkpoint differs')
        manifest = engine.info['source']['manifest_path']
        if hashlib.sha256((root / manifest).read_bytes()).hexdigest() != engine.info['files']['manifest.json']:
            raise ValueError('Dataset manifest differs')
        data = NextTokenDataset('val', root, manifest_path=manifest)
        start = time.perf_counter()
        scores = evaluate(engine.model, build_dataloader(data, 16), device='cpu', expected_targets=data.target_count)
        error = abs(scores['mean_nll'] - expected['mean_nll'])
        result = dict(
            model=name,
            split='val',
            scores=scores,
            expected=expected,
            weights_sha256=engine.info['files']['model.pt'],
            reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
            seconds=time.perf_counter() - start,
            absolute_nll_error=error,
            absolute_nll_tolerance=1e-5,
            passed=error <= 1e-5 and scores['n_scored_tokens'] == expected['n_scored_tokens'],
        )
        (output / (name + '.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
        results.append(result)
        print(name, 'NLL error', error, 'targets', scores['n_scored_tokens'], 'passed', result['passed'], flush=True)
        if not result['passed']:
            raise ValueError('Exported bundle failed validation equivalence')
        del engine, data
    (output / 'verification.json').write_text(
        json.dumps(
            dict(
                passed=True,
                models=5,
                scope='Fresh CPU FP32 validation from inference bundles, tolerance 1e-5 absolute mean NLL vs saved CUDA result. No test or new training.',
                results=results,
            ),
            indent=2,
        ),
        encoding='utf-8',
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path)
    a = p.parse_args()
    run(a.root, a.output, a.reference_dir)
