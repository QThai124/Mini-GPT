"""Verify completed v5 phases from checkpoints, actual target counts and locked inputs."""
import argparse
import json
import math
from pathlib import Path

from train.checkpoint import load_checkpoint
from train.common import file_hash, read_json, write_json


def audit(root):
    design = read_json(root / 'design-lock.json')
    manifest_path = Path(design['config']['manifest'])
    assert file_hash(manifest_path) == design['manifest_sha256']
    manifest = read_json(manifest_path)
    assert file_hash(manifest['tokenizer']['file']) == manifest['tokenizer']['sha256']
    for spec in manifest['split']['files'].values():
        assert file_hash(spec['file']) == spec['sha256']
    pilot = read_json(root / 'pilot-results.json')
    assert len(pilot['checks']) == 4 and all(pilot['checks'].values())
    completed, incomplete = [], []
    for folder in sorted(root.glob('phase-*')):
        if not folder.is_dir():
            continue
        if not (folder / 'summary.json').exists():
            incomplete.append(folder.as_posix())
            continue
        summary = read_json(folder / 'summary.json')
        if summary['status'] != 'completed':
            incomplete.append(folder.as_posix())
            continue
        config = read_json(folder / 'config.json')
        train, provenance = config['train'], config['provenance']
        assert train['max_steps'] is None, 'Audit full epochs only'
        assert provenance['source_sha256'] == design['source']['source_sha256']
        assert provenance['manifest_sha256'] == design['manifest_sha256']
        record = manifest['split']['files']['train']
        expected_steps = math.ceil(math.ceil(record['examples'] / train['batch_size']) / train['grad_accumulation']) * train['epochs']
        expected_targets = record['expected_targets_with_eos'] * train['epochs']
        events = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
        assert [r['step'] for r in events] == list(range(1, expected_steps+1))
        assert sum(r['train']['n_scored_tokens'] for r in events) == expected_targets
        assert summary['state']['step'] == expected_steps
        assert summary['state']['tokens_seen'] == expected_targets == events[-1]['tokens_seen']
        for event in events:
            assert math.isfinite(event['train']['mean_nll']) and math.isfinite(event['gradient_norm'])
            if 'validation' in event:
                assert event['validation']['n_scored_tokens'] == manifest['split']['files']['val']['expected_targets_with_eos']
                assert math.isfinite(event['validation']['mean_nll'])
        checkpoints = {}
        for choice in ('best', 'last'):
            path = folder / (choice+'.pt')
            saved = load_checkpoint(path)
            assert saved['provenance'] == provenance
            state = saved['state']
            assert state['tokens_seen'] == events[state['step']-1]['tokens_seen']
            if choice == 'last':
                assert state['step'] == expected_steps and state['tokens_seen'] == expected_targets
            checkpoints[choice] = dict(sha256=file_hash(path), parent_sha256=provenance['initialization_checkpoint_sha256'],
                step=state['step'], answer_targets=state['tokens_seen'])
            del saved
        completed.append(dict(folder=folder.as_posix(), epochs=train['epochs'], steps=expected_steps,
            answer_targets=expected_targets, seconds=summary['state']['elapsed_seconds'], checkpoints=checkpoints))
    if not completed:
        raise ValueError(f'No completed phases in {root}')
    return dict(root=root.as_posix(), source_sha256=design['source']['source_sha256'],
        manifest_sha256=design['manifest_sha256'], completed_phases=completed, incomplete_phases=incomplete,
        planned_phases=len(design['rates']), actual_completed_phases=len(completed),
        actual_completed_answer_targets=sum(r['answer_targets'] for r in completed), pilot=pilot['checks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    studies = [audit(root) for root in args.root]
    write_json(args.output, dict(status='verified_completed_phases', studies=studies,
        scope='Checks full completed phases, not unfinished/planned work. Does not open model test results, certify factual quality or audit pre-v5 training.'))
    print('Verified', sum(s['actual_completed_phases'] for s in studies), 'completed phases')


if __name__ == '__main__':
    main()
