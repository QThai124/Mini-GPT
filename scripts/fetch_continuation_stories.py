"""Fetch one pinned, public Vietnamese story shard for a bounded data pilot."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path('runs/continuation-recovery-20261129/raw')
REPO = 'nampdn-ai/tinystories-vietnamese'
REVISION = 'eb37a7aa8cc44ad9841175163a460fed5c2c1b24'


def download(url, destination):
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_suffix(destination.suffix + '.partial')
    with urllib.request.urlopen(url, timeout=90) as src, temporary.open('xb') as dst:
        while chunk := src.read(1024 * 1024):
            dst.write(chunk)
    temporary.rename(destination)
    with destination.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(file=destination.name, bytes=destination.stat().st_size, sha256=digest, url=url)


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    records=[]
    for name in ['README.md', '200000.parquet']:
        records.append(download(f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}', ROOT/name))
        print(name, records[-1]['bytes'], flush=True)
    upstream=json.load(urllib.request.urlopen('https://huggingface.co/api/datasets/roneneldan/TinyStories',timeout=30))
    records.append(download(f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{upstream['sha']}/README.md",ROOT/'upstream-README.md'))
    source=dict(repository=REPO,revision=REVISION,files=records,upstream_repository='roneneldan/TinyStories',
                upstream_revision=upstream['sha'],declared_translation_license='mit',upstream_license='cdla-sharing-1.0',
                provenance='Vietnamese translation of synthetic TinyStories; not human-authored prose. Translation quality requires audit.',
                selection='First 200000-row shard by numeric filename; bounded pilot, not full dataset. No model checkpoint downloaded.')
    (ROOT/'source.json').write_text(json.dumps(source,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
