"""Audit complete v4 runs, target budgets and selected-checkpoint lineage."""
import argparse
import json
import math
from pathlib import Path

from evaluate.instruction import lexical_scores
from train.checkpoint import load_checkpoint
from train.common import file_hash, read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/instruction-v4-diverse'))
    p.add_argument('--ancestor-root', type=Path, action='append', default=[])
    p.add_argument('--output', type=Path, default=Path('outputs/instruction-v4-results/run-audit.json'))
    a = p.parse_args(); design = read_json(a.root / 'design-lock.json')
    lock = read_json(a.root / 'selection-lock.json')
    assert read_json(a.root / 'progress.json')['stage'] == 'completed'
    roots = [*a.ancestor_root, a.root]
    designs = {str(root): read_json(root / 'design-lock.json') for root in roots}
    manifest = read_json(design['manifest_path'])
    assert file_hash(design['manifest_path']) == design['manifest_sha256']
    nodes = {}; runs = []
    for folder in sorted(p for root in roots for p in root.iterdir()):
        if not folder.is_dir() or not folder.name.startswith(('candidate-', 'phase-')):continue
        cfg = read_json(folder / 'config.json'); train = cfg['train']
        run_design = designs[str(folder.parent)]
        run_manifest = read_json(cfg['provenance']['manifest_path'])
        record = run_manifest['split']['files']['train']
        summary = read_json(folder / 'summary.json'); assert summary['status'] == 'completed'
        expected_steps = math.ceil(math.ceil(record['examples'] / train['batch_size']) / train['grad_accumulation']) * train['epochs']
        expected_targets = record['expected_targets_with_eos'] * train['epochs']
        events = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
        assert [r['step'] for r in events] == list(range(1, expected_steps + 1))
        assert sum(r['train']['n_scored_tokens'] for r in events) == expected_targets == events[-1]['tokens_seen']
        for event in events:
            assert math.isfinite(event['train']['mean_nll']) and math.isfinite(event['gradient_norm'])
            if 'validation' in event:assert event['validation']['n_scored_tokens'] == run_manifest['split']['files']['val']['expected_targets_with_eos']
        saved_records = {}
        for kind in ('best', 'last'):
            path = folder / (kind + '.pt'); saved = load_checkpoint(path)
            sha = file_hash(path)
            assert saved['provenance']['source_sha256'] == run_design['source']['source_sha256']
            assert saved['provenance']['manifest_sha256'] == run_design['manifest_sha256']
            state = saved['state']; event = events[state['step'] - 1]
            assert state['tokens_seen'] == event['tokens_seen']
            node = {'checkpoint': str(path), 'sha256': sha, 'parent_sha256': saved['provenance']['initialization_checkpoint_sha256'],
                    'step': state['step'], 'answer_targets': state['tokens_seen']}
            nodes[sha] = node; saved_records[kind] = node
            if kind == 'last':assert state['tokens_seen'] == expected_targets and state['step'] == expected_steps
            del saved
        runs.append({'folder': str(folder), 'steps': expected_steps, 'answer_targets_spent': expected_targets,
                     'seconds': summary['state']['elapsed_seconds'], 'checkpoints': saved_records})
    cursor = lock['selected']['sha256']; lineage = []; visited = set()
    while cursor in nodes:
        assert cursor not in visited; visited.add(cursor)
        node = nodes[cursor]; lineage.append(node); cursor = node['parent_sha256']
    expected_base = designs[str(roots[0])]['initialization_checkpoint_sha256']
    assert cursor == expected_base
    test_hashes = {'selected-test.json': lock['selected']['sha256'],
                   lock['baseline']['label'] + '-test.json': lock['baseline']['sha256']}
    for name, expected_hash in test_hashes.items():
        result = read_json(a.root / name)
        assert result['checkpoint_sha256'] == expected_hash
        assert expected_hash in lock['test_checkpoint_sha256']
        assert result['manifest_sha256'] == design['manifest_sha256']
        assert len(result['results']) == 256 and result['split'] == 'test'
        for kind in ('known', 'reading'):
            spec = manifest['evaluation']['test_' + kind]
            assert file_hash(spec['file']) == spec['sha256']
            cases = read_json(spec['file'])
            rows = [r for r in result['results'] if r['suite'] == kind]
            assert len(rows) == len(cases) == 128
            for row, case in zip(rows, cases):
                assert all(row[key] == value for key, value in case.items())
                scores = lexical_scores(row['prediction'], case['response'])
                assert scores == row['scores']
            summary = result['summaries'][kind]
            assert summary['examples'] == len(rows)
            for key in ('exact_match', 'token_f1', 'word_trigram_repeat', 'replacement_characters'):
                assert abs(summary[key] - sum(r['scores'][key] for r in rows) / len(rows)) < 1e-12
            assert summary['eos_rate'] == sum(r['stop'] == 'eos' for r in rows) / len(rows)
        score = sum(result['summaries'][kind]['token_f1'] for kind in ('known', 'reading')) / 2
        assert abs(score - result['selection_score']) < 1e-12
    write_json(a.output, {'status': 'verified', 'source_sha256': design['source']['source_sha256'],
        'manifest_sha256': design['manifest_sha256'], 'runs': runs,
        'all_candidate_answer_targets_spent': sum(r['answer_targets_spent'] for r in runs),
        'selected_v4_answer_targets_in_lineage': sum(r['answer_targets'] for r in lineage),
        'lineage_selected_to_initial_checkpoint': lineage, 'initial_checkpoint_sha256': cursor,
        'scope': 'Counts v4 answer targets only; v3 LM pretraining budget is reported separately',
        'selection': lock})
    print('Verified', len(runs), 'complete runs')


if __name__ == '__main__':main()
