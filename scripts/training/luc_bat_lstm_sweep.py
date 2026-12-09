"""Run all four formal LSTM trials, select by val NLL, and lock their hashes.

Existing completed trials are verified and reused. Interrupted trials resume
only with the trainer's exact source/data/runtime checks. Never opens test.
"""
import argparse
from pathlib import Path

from scripts.training.train_luc_bat import LR_GRID, choose_lr, run
from train.common import file_hash, read_json, source_provenance, write_json


def trial(root, lr, seed):
    directory = root / f'lstm-lr{lr:g}-seed{seed}'
    summary = directory / 'summary.json'
    if summary.exists() and read_json(summary)['status'] == 'completed':
        state = read_json(summary)['state']
        if (state['step'], state['tokens_seen']) != (1640, 558600):
            raise ValueError('Completed trial has the wrong target/update budget')
        receipt = read_json(directory / 'selected-checkpoint.json')
        if receipt['pilot'] or receipt['run_status'] != 'completed':
            raise ValueError('A pilot/unfinished trial cannot enter LR selection')
        if (receipt['seed'], receipt['learning_rate']) != (seed, lr):
            raise ValueError('Trial identity differs from requested seed/LR')
        if receipt['checkpoint_sha256'] != file_hash(receipt['checkpoint']):
            raise ValueError('Selected checkpoint changed')
        if receipt['provenance']['source_sha256'] != source_provenance(Path('.'), schema=2)['source_sha256']:
            raise ValueError('Source changed since the completed trial')
    else:
        last = directory / 'last.pt'
        run(directory, lr, seed, resume=last if last.exists() else None)
        receipt = read_json(directory / 'selected-checkpoint.json')
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Selection is already frozen; choose another evidence path')
    candidates = [trial(a.run_root, lr, 1201) for lr in LR_GRID]
    chosen = choose_lr(candidates)
    second = trial(a.run_root, chosen['learning_rate'], 1202)
    write_json(a.output, {'status': 'lstm_complete_gpt_results_still_required_before_test',
                         'selection_split': 'val', 'tie_tolerance_nats': 0.001,
                         'chosen_learning_rate': chosen['learning_rate'],
                         'candidates_seed1201': candidates,
                         'selected': [chosen, second], 'test_opened': False})
    print(f"Frozen LSTM LR: {chosen['learning_rate']}; both seeds complete", flush=True)


if __name__ == '__main__':
    main()
