"""Collect training records and every scored answer without optimizer weights."""
from pathlib import Path
import shutil

from train.common import file_hash, read_json, write_json


def main():
    output = Path('outputs/instruction-v4-results')
    evidence = output / 'evidence'
    evidence.mkdir(exist_ok=False)
    records = {}
    for root in map(Path, ('runs/instruction-v4', 'runs/instruction-v4-diverse', 'runs/instruction-v4-robust')):
        for source in sorted(root.rglob('*')):
            if not source.is_file() or source.suffix not in ('.json', '.jsonl', '.log'):
                continue
            relative = source.relative_to(Path('runs'))
            target = evidence / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            assert file_hash(target) == file_hash(source)
            records[relative.as_posix()] = {'sha256': file_hash(target), 'bytes': target.stat().st_size}
    lock = Path('runs/instruction-v4-robust/selection-lock.json')
    assert read_json('runs/instruction-v4-robust/progress.json')['stage'] == 'completed'
    target = output / 'selection-lock.json'
    if target.exists():raise FileExistsError(target)
    shutil.copyfile(lock, target)
    write_json(evidence / 'index.json', {'files': records, 'selected_checkpoint_sha256': read_json(lock)['selected']['sha256'],
        'scope': 'Full checkpoints remain in local runs and remote archives; release bundles contain inference weights.'})
    print('Collected', len(records), 'evidence files')


if __name__ == '__main__':main()
