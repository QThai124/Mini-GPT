"""Build the topic-9 product package in a new directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from scripts.package_contents import PRODUCT_DOCS, is_product_source, validate_files


def collect_files():
    root = Path.cwd().resolve()
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode('utf-8').split('\0')
    selected = {Path(name) for name in tracked if name and is_product_source(name) and (root / name).is_file()}
    for folder in ('outputs/course-training-analysis-20261129-r2',
                   'outputs/course-decoding-balanced-20261129',
                   'outputs/course-bundle-validation-20261129',
                   'outputs/member-c-attention-20261202',
                   'outputs/wiki-v4-results',
                   'outputs/instruction-v5-results'):
        selected.update(p for p in Path(folder).rglob('*') if p.is_file())
    selected.update(Path(p) for p in ('outputs/v3-expanded/manifest-256.json',
                                      'outputs/v3-expanded/splits/val.jsonl'))
    selected.update(Path(p) for p in ('outputs/ngay-2/manifest-v1.json',
                                      'outputs/ngay-2/tokenizer-v1/tokenizer.json',
                                      'outputs/v3-expanded/tokenizer/tokenizer.json',
                                      'outputs/quality-v5b1/tokenizer.json'))
    for folder in ('outputs/multiseed-5090', 'outputs/member-c-5090', 'outputs/sampling-study',
                   'outputs/ngram-v2-grouped', 'outputs/v2-grouped'):
        selected.update(p for p in Path(folder).rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv', '.md', '.png', '.gz'))
    for model in ('lstm-v2', 'gpt-small-v2', 'gpt-medium-v2', 'gpt-large-v2', 'gpt-quality-v3'):
        selected.update(Path('artifacts/models', model) / n for n in ('bundle.json', 'manifest.json', 'model.pt', 'tokenizer.json'))
    selected.update(Path(n) for n in ('README.md', 'START_HERE.md', 'README-manhnguyen.md', 'RUN_COURSE_DEMO.cmd',
                                     'RUN_DEMO.cmd', 'setup_cpu.ps1', 'pyproject.toml', 'requirements.txt',
                                     'requirements-report.txt', 'requirements-cpu.txt', 'output/pdf/Nhom14_DeTai09.pdf',
                                     'output/presentation/Nhom14_DeTai09-research.pptx',
                                     'output/presentation/Nhom14_DeTai09-research.pdf'))
    selected.update(Path('docs', name) for name in PRODUCT_DOCS)
    validate_files(root, selected)
    return selected


def build(destination):
    root = Path.cwd().resolve()
    target = Path(destination).resolve()
    if not target.is_relative_to(root / 'dist') or target.exists():
        raise ValueError('Choose a new directory under dist')
    selected = collect_files()
    target.mkdir(parents=True)
    manifest = {}
    for p in sorted(selected):
        dest = target / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        with dest.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        manifest[p.as_posix()] = dict(sha256=digest, bytes=dest.stat().st_size)
    record = dict(version='1.3.1-course', files=manifest,
                  scope='Topic9 LM demo, source, v2 data, saved results, report and group-14 slides. Five LM bundles; '
                        'no gpt-wiki-v4, instruction model or reference database. Saved wiki-eval, attention and '
                        'instruction-model results back the report. Not an exact-resume training checkpoint package.')
    (target / 'RELEASE_MANIFEST.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return dict(path=str(target), files=len(manifest), bytes=sum(r['bytes'] for r in manifest.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output')
    group.add_argument('--list-files', action='store_true')
    args = parser.parse_args()
    print(json.dumps(sorted(p.as_posix() for p in collect_files()) if args.list_files else build(args.output)))
