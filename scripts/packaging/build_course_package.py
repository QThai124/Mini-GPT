"""Build the topic-9 product package in a new directory."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import subprocess

from scripts.packaging.package_contents import PRODUCT_DOCS, is_product_source, validate_files
from train.common import write_json

MODELS = (
    'gpt-wiki-v5',
    'gpt-wiki-v4',
    'lstm-v4',
    'gpt-small-v4',
    'gpt-medium-v4',
    'lstm-v2',
    'gpt-small-v2',
    'gpt-medium-v2',
    'gpt-large-v2',
    'gpt-quality-v3',
)
KNOWLEDGE = 'artifacts/knowledge/wiki-reference-v8'
KNOWLEDGE_FILES = ('index.json', 'knowledge.sqlite', 'names.sqlite', 'deep.sqlite')
# Bundles exported under a run name are distributed under their folder name.
BUNDLE_NAMES = {'gpt-wiki-v5': 'gpt-wiki-v5'}
# Evidence cited by docs/RESULTS_WIKI_EVAL.md and docs/REFERENCE_SEARCH.md; tracked files only.
TRACKED_EVIDENCE = (
    'outputs/wiki-eval-v1-dev',
    'outputs/wiki-eval-v3-test-B',
    'outputs/wiki-core-val-v1',
    'outputs/name-lookup',
    'outputs/passage-detail-dev',
    'outputs/core-knowledge-pilot',
    'outputs/core-knowledge-pilot-3k',
    'outputs/retrieval-study/acceptance-v2',
)


def collect_files():
    root = Path.cwd().resolve()
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode('utf-8').split('\0')
    # Source files not committed yet are packaged too; ignored files are not.
    new = (
        subprocess.check_output(['git', 'ls-files', '-z', '--others', '--exclude-standard'], cwd=root)
        .decode('utf-8')
        .split('\0')
    )
    selected = {Path(name) for name in tracked + new if name and is_product_source(name) and (root / name).is_file()}
    for folder in (
        'outputs/course-training-analysis-20261129-r2',
        'outputs/course-decoding-balanced-20261129',
        'outputs/course-bundle-validation-20261129',
        'outputs/member-c-attention-20261202',
        'outputs/wiki-v4-results',
        'outputs/instruction-v5-results',
        'outputs/benchmark-v4-20261208',
        'outputs/benchmark-v4-tables',
        'outputs/course-decoding-v4',
        'outputs/luc-bat-v4-20261209',
        'outputs/gpt-wiki-v5-heldout',
        'outputs/course-decoding-v5',
    ):
        selected.update(p for p in Path(folder).rglob('*') if p.is_file())
    selected.update(Path(p) for p in ('outputs/v3-expanded/manifest-256.json', 'outputs/v3-expanded/splits/val.jsonl'))
    selected.update(
        Path(p)
        for p in (
            'outputs/ngay-2/manifest-v1.json',
            'outputs/ngay-2/tokenizer-v1/tokenizer.json',
            'outputs/v3-expanded/tokenizer/tokenizer.json',
        )
    )
    for folder in (
        'outputs/multiseed-5090',
        'outputs/member-c-5090',
        'outputs/sampling-study',
        'outputs/ngram-v2-grouped',
        'outputs/v2-grouped',
    ):
        selected.update(
            p
            for p in Path(folder).rglob('*')
            if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv', '.md', '.png', '.gz')
        )
    selected.update(
        Path(name) for name in tracked if name and any(name.startswith(folder + '/') for folder in TRACKED_EVIDENCE)
    )
    for model in MODELS:
        selected.update(
            Path('artifacts/models', model) / n for n in ('bundle.json', 'manifest.json', 'model.pt', 'tokenizer.json')
        )
    selected.update(Path(KNOWLEDGE) / n for n in KNOWLEDGE_FILES)
    selected.update(
        Path(n)
        for n in (
            'README.md',
            'START_HERE.md',
            'docs/DATA_PIPELINE.md',
            'outputs/README.md',
            'RUN_DEMO.cmd',
            'setup_cpu.ps1',
            'pyproject.toml',
            'requirements.txt',
            'requirements-report.txt',
            'requirements-cpu.txt',
            'requirements-data.txt',
            'output/pdf/Nhom14_DeTai09.pdf',
            'output/presentation/Nhom14_DeTai09-slides-beamer.pdf',
        )
    )
    selected.update(Path('docs', name) for name in PRODUCT_DOCS)
    validate_files(root, selected)
    return selected


def _absolute_values(node, pointer=''):
    if isinstance(node, dict):
        for key, value in node.items():
            escaped = key.replace('~', '~0').replace('/', '~1')
            yield from _absolute_values(value, f'{pointer}/{escaped}')
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _absolute_values(value, f'{pointer}/{index}')
    elif isinstance(node, str) and (PurePosixPath(node).is_absolute() or PureWindowsPath(node).drive):
        yield pointer, node


def relative_bundle_manifest(bundle, root):
    """Replace absolute training-machine paths in a copied bundle manifest by repository paths.

    Each absolute path becomes its longest suffix (at least two parts) that exists under root.
    bundle.json gets the new file hash and a manifest_edits record with the original hash,
    which the weights' provenance still names. Returns the record, or None if nothing changed.
    """
    bundle, root = Path(bundle), Path(root)
    path, descriptor_path = bundle / 'manifest.json', bundle / 'bundle.json'
    raw = path.read_bytes()
    found = list(_absolute_values(json.loads(raw)))
    if not found:
        return None
    descriptor = json.loads(descriptor_path.read_text(encoding='utf-8'))
    original = hashlib.sha256(raw).hexdigest()
    if descriptor['files']['manifest.json'] != original or 'manifest_edits' in descriptor:
        raise ValueError(f'{bundle.name}: manifest.json does not match bundle.json')
    text, changes = raw.decode('utf-8'), []
    for pointer, value in found:
        parts = PurePosixPath(value.replace('\\', '/')).parts
        relative = next(
            (
                PurePosixPath(*parts[i:])
                for i in range(1, len(parts) - 1)
                if (root / PurePosixPath(*parts[i:])).exists()
            ),
            None,
        )
        literal = json.dumps(value, ensure_ascii=False)
        if relative is None or text.count(literal) != 1:
            raise ValueError(f'{bundle.name}: no unique repository path for {pointer}')
        text = text.replace(literal, json.dumps(relative.as_posix(), ensure_ascii=False))
        changes.append(
            dict(
                pointer=pointer,
                value=relative.as_posix(),
                reason='absolute path on the training machine replaced by the repository path',
            )
        )
    edited = text.encode('utf-8')
    path.write_bytes(edited)
    descriptor['files']['manifest.json'] = hashlib.sha256(edited).hexdigest()
    descriptor['manifest_edits'] = dict(original_sha256=original, changes=changes)
    write_json(descriptor_path, descriptor)
    return descriptor['manifest_edits']


def named_bundle(bundle, name):
    """Give a copied bundle the name it is distributed under. Returns the edit record, or None if unchanged."""
    path = Path(bundle) / 'bundle.json'
    descriptor = json.loads(path.read_text(encoding='utf-8'))
    if descriptor['name'] == name:
        return None
    record = dict(original=descriptor['name'], value=name, reason='run name replaced by the distributed bundle name')
    descriptor['name'] = name
    write_json(path, descriptor)
    return record


def build(destination):
    root = Path.cwd().resolve()
    target = Path(destination).resolve()
    if not target.is_relative_to(root / 'dist') or target.exists():
        raise ValueError('Choose a new directory under dist')
    selected = collect_files()
    target.mkdir(parents=True)
    for p in sorted(selected):
        dest = target / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    edits = {
        model: record
        for model in MODELS
        if (record := relative_bundle_manifest(target / 'artifacts/models' / model, root))
    }
    names = {
        model: record
        for model, name in BUNDLE_NAMES.items()
        if (record := named_bundle(target / 'artifacts/models' / model, name))
    }
    manifest = {}
    for p in sorted(selected):
        dest = target / p
        with dest.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        manifest[p.as_posix()] = dict(sha256=digest, bytes=dest.stat().st_size)
    record = dict(
        version='1.6.0-course',
        files=manifest,
        bundle_manifest_edits=edits,
        bundle_name_edits=names,
        scope='Topic9 LM demo, source, v2 data, saved results, report and group-14 slides. The app runs '
        'gpt-wiki-v5 and reads Wikipedia passages from the bundled reference database with its name '
        'and sentence stores; gpt-wiki-v4 is the previous app model and, with the LSTM, GPT-S and GPT-M '
        'v4 bundles, the seed-3101 networks of the report benchmark; five earlier LM bundles '
        'reproduce earlier results. No instruction model. Not an exact-resume training '
        'checkpoint package.',
    )
    (target / 'RELEASE_MANIFEST.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return dict(path=str(target), files=len(manifest), bytes=sum(r['bytes'] for r in manifest.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output')
    group.add_argument('--list-files', action='store_true')
    args = parser.parse_args()
    print(json.dumps(sorted(p.as_posix() for p in collect_files()) if args.list_files else build(args.output)))
