"""Make explicit training-only replay without rewriting source records.

This is a sampling intervention, not newly collected text. Every repeated line
must already occur exactly once in the frozen parent training file.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(root, manifest_path, focus_path, focus_sha256, output, extra_copies):
    root, output = Path(root), Path(output)
    if type(extra_copies) is not int or extra_copies < 1:
        raise ValueError('Positive integer replay count required')
    if output.exists():
        raise ValueError('Use a new output directory')
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    parent = root / manifest['split']['files']['train']['file']
    if digest(parent) != manifest['split']['files']['train']['sha256']:
        raise ValueError('Parent hash mismatch')
    if digest(focus_path) != focus_sha256:
        raise ValueError('Focus hash mismatch')
    lines = Path(focus_path).read_bytes().splitlines(keepends=True)
    if not lines or any(not line.endswith(b'\n') for line in lines):
        raise ValueError('Nonempty newline-terminated focus required')
    focus = {}
    targets = 0
    for line in lines:
        row = json.loads(line)
        if row['id'] in focus or row.get('split') != 'train' or row.get('data_category') != 'vietnamese_news':
            raise ValueError('Duplicate ID or non-training news focus')
        if type(row.get('targets_with_eos')) is not int or row['targets_with_eos'] <= 0:
            raise ValueError('Invalid target count')
        focus[row['id']] = line
        targets += row['targets_with_eos']
    found = set()
    parent_rows = 0
    last_line = b''
    with parent.open('rb') as stream:
        for line in stream:
            row = json.loads(line)
            parent_rows += 1
            if row['id'] in focus:
                if line != focus[row['id']] or row['id'] in found:
                    raise ValueError('Focus must be byte-exact and unique in parent')
                found.add(row['id'])
            last_line = line
    if found != focus.keys() or parent_rows != manifest['split']['files']['train']['articles']:
        raise ValueError('Missing focus or parent count mismatch')
    if not last_line.endswith(b'\n'):
        raise ValueError('Parent must end with newline')
    output.mkdir(parents=True, exist_ok=False)
    train = output / 'train.jsonl'
    with train.open('xb') as dest, parent.open('rb') as source:
        while block := source.read(8 * 1024 * 1024):
            dest.write(block)
        for _ in range(extra_copies):
            dest.writelines(lines)
    result = copy.deepcopy(manifest)
    record = result['split']['files']['train']
    parent_targets = record['expected_targets_with_eos']
    record.update(file=train.resolve().relative_to(root.resolve()).as_posix(), sha256=digest(train),
                  articles=parent_rows + extra_copies * len(lines),
                  expected_targets_with_eos=parent_targets + extra_copies * targets)
    result['version'] = output.name
    result['replay'] = dict(parent_manifest_sha256=digest(manifest_path),
        parent_train_sha256=digest(parent), focus_sha256=focus_sha256,
        unique_focus_rows=len(lines), unique_focus_targets=targets, extra_copies=extra_copies,
        focus_target_share=(extra_copies + 1) * targets / record['expected_targets_with_eos'],
        duplicate_records_are_intentional=True, added_unique_text=False,
        scope='Exact parent train byte prefix plus declared copies of exact train rows; heldout files unchanged.')
    (output / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='.')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--focus', required=True)
    parser.add_argument('--focus-sha256', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--extra-copies', type=int, required=True)
    args = parser.parse_args()
    result = build(args.root, args.manifest, args.focus, args.focus_sha256, args.output, args.extra_copies)
    print(json.dumps(result['replay'], ensure_ascii=False))
