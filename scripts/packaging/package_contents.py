"""Shared file selection for distributable source and documentation."""

from pathlib import Path


PRODUCT_DOCS = frozenset(
    {
        'DEMO.md',
        'ENVIRONMENT.md',
        'TRAINING_GUIDE.md',
        'GPU_TRAINING.md',
        'GROUPED_SPLIT.md',
        'RESULTS_MULTISEED.md',
        'RESULTS_5090.md',
        'SAMPLING_STUDY.md',
        'RESULTS_V3.md',
        'RESULTS_INSTRUCTION_V4.md',
        'MODEL_CARD.md',
        'REFERENCE_SEARCH.md',
        'COURSE_TECHNICAL.md',
        'RESULTS_PAIRED_NEWS.md',
        'RESULTS_WIKI_EVAL.md',
        'RESULTS_INSTRUCTION_V5.md',
        'CODE_STRUCTURE.md',
        'DATA_PIPELINE.md',
        'MODEL_IMPLEMENTATION.md',
    }
)
ROOT_FILES = frozenset(
    {
        'README.md',
        'START_HERE.md',
        'RUN_DEMO.cmd',
        'setup_cpu.ps1',
        'pyproject.toml',
        'requirements.txt',
        'requirements-report.txt',
        'requirements-cpu.txt',
        'requirements-data.txt',
    }
)
CODE_FOLDERS = frozenset({'data', 'models', 'train', 'evaluate', 'inference', 'scripts', 'tests'})


def is_product_source(name):
    """Select supported source types and named product documents only."""
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or any(p.startswith('.') for p in path.parts):
        return False
    if len(path.parts) == 1:
        return path.name in ROOT_FILES
    folder = path.parts[0]
    if folder == 'docs':
        return len(path.parts) == 2 and path.name in PRODUCT_DOCS
    if folder in CODE_FOLDERS:
        return path.suffix in {'.py', '.json'} and '__pycache__' not in path.parts
    if folder == 'configs':
        return path.suffix in {'.json', '.jsonl'}
    if folder == 'experiments':
        return path.suffix in {'.py', '.json', '.md'} and '__pycache__' not in path.parts
    if folder == 'slides':
        return len(path.parts) <= 3 and path.suffix in {'.tex', '.png'}
    if folder == 'report':
        return len(path.parts) == 2 and path.suffix in {'.tex', '.bib', '.bst', '.sty', '.md'}
    return False


def validate_files(root, selected):
    root = Path(root).resolve()
    for name in selected:
        path = Path(name)
        source = root / path
        if (
            path.is_absolute()
            or '..' in path.parts
            or not source.resolve().is_relative_to(root)
            or not source.is_file()
        ):
            raise ValueError(f'Missing or external file: {name}')
