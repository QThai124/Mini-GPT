"""Build a product release without overwriting an existing version."""

import hashlib
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import re
import tomllib
import zipfile

from train.common import write_json
from scripts.packaging.package_contents import PRODUCT_DOCS, is_product_source, validate_files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version')
    args=parser.parse_args()
    root = Path.cwd()
    version=tomllib.loads((root/'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    requested = args.version or version
    if not re.fullmatch(r'\d+\.\d+\.\d+',requested):raise ValueError('Use a numeric major.minor.patch version')
    if version!=requested:raise ValueError('Package version differs from pyproject.toml')
    instruction_release = tuple(map(int, version.split('.'))) >= (1, 2, 0)
    target = root / f"dist/Mini-GPT-{version}"
    archive = Path(str(target) + ".zip")
    if target.exists() or archive.exists():
        raise FileExistsError("Release already exists; keep it and use a new version for subsequent builds")
    paths = subprocess.check_output(["git", "ls-files", "-z"], text=True).split('\0')
    selected = {p for p in paths if p and is_product_source(p) and (root / p).is_file()}
    selected.update(f'docs/{name}' for name in PRODUCT_DOCS)
    selected.update(p for p in paths if p.startswith(('outputs/', 'output/figures/')) and (root / p).is_file())
    selected.update(p.as_posix() for p in Path("artifacts/models").glob("*/*") if p.is_file())
    selected.update(p.as_posix() for p in Path("outputs/v2-grouped/splits").glob("*.jsonl"))
    selected.update(p.as_posix() for p in Path('outputs/v3-expanded/splits').glob('*.jsonl'))
    selected.update(p.as_posix() for p in Path('artifacts/knowledge/wiki-reference-v3-alias').glob('*') if p.is_file())
    required={'artifacts/models/gpt-quality-v3/bundle.json','artifacts/knowledge/wiki-reference-v3-alias/index.json',
              'outputs/quality-v3/selection-lock.json','docs/RESULTS_V3.md'}
    if instruction_release:
        required.update({'artifacts/models/gpt-instruction-v4/bundle.json', 'docs/RESULTS_V4.md',
                         'outputs/instruction-v4-results/selection-lock.json',
                         'outputs/instruction-v4-results/run-audit.json',
                         'outputs/instruction-v4-results/bundle-validation.json'})
    if not required<=selected:raise ValueError(f'Release prerequisites missing: {sorted(required-selected)}')
    if instruction_release:
        lock = json.loads((root/'outputs/instruction-v4-results/selection-lock.json').read_text(encoding='utf-8'))
        bundle = json.loads((root/'artifacts/models/gpt-instruction-v4/bundle.json').read_text(encoding='utf-8'))
        if bundle['checkpoint_sha256'] != lock['selected']['sha256']:
            raise ValueError('Instruction bundle does not match locked selection')
        for name in ('run-audit', 'bundle-validation'):
            evidence = json.loads((root/f'outputs/instruction-v4-results/{name}.json').read_text(encoding='utf-8'))
            if evidence['status'] != 'verified':raise ValueError(f'Unverified {name}')
            evidence_hash = (evidence['selection']['selected']['sha256'] if name == 'run-audit'
                             else evidence['checkpoint_sha256'])
            if evidence_hash != lock['selected']['sha256']:
                raise ValueError(f'{name} refers to a different checkpoint')
    validate_files(root, selected)
    target.mkdir(parents=True)
    for name in sorted(selected):
        source = root / name
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    files = {}
    for path in sorted(target.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files[path.relative_to(target).as_posix()] = {"bytes": path.stat().st_size, "sha256": digest}
    write_json(target / "RELEASE_MANIFEST.json", {"version": version,
        "purpose": ("experimental project-trained Vietnamese definitions and supplied-passage reading, completion and attributed lookup"
                    if instruction_release else "offline Vietnamese completion and attributed reference lookup, with reproducible experiments"),
        "files": files})
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for path in sorted(target.rglob("*")):
            if path.is_file():
                output.write(path, path.relative_to(target.parent))
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(json.dumps({"archive": str(archive), "sha256": digest, "bytes": archive.stat().st_size, "files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
