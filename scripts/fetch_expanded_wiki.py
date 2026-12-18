"""Download the four pinned public Wikipedia shards and verify LFS hashes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION = "859a94672c6c0a0cfd1c19c5506d02e0e4604cda"
SHARDS = [
    ("train-00000-of-00004.parquet", 291484901, "ec53cc9899be9287b10785c794745eeef94b2df52970ba2ebd1808bfa8d1599a"),
    ("train-00001-of-00004.parquet", 70991827, "d1e724ebca841a6ca38d7b32a62cb99e81c32368ae05f48c779f5f11d0122b35"),
    ("train-00002-of-00004.parquet", 50874653, "f364415cd7ccffc02651843ef2a12a80c5e217a08274b930bc1a1746b544622f"),
    ("train-00003-of-00004.parquet", 316206207, "0f5c15b2c8836c02547c796a817dd85b980897916259ed9e8f76580482f0cb77"),
]


def fetch(item):
    name, size, digest = item
    folder = Path("runs/wiki-shards-v3")
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / name
    if not destination.exists():
        temporary = destination.with_suffix(".partial")
        if temporary.exists():
            raise FileExistsError(f"Preserve incomplete download for inspection: {temporary}")
        url = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{REVISION}/20231101.vi/{name}"
        request = urllib.request.Request(url, headers={"User-Agent": "MiniGPT-reproducible-dataset/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("xb") as output:
            while chunk := response.read(8 * 1024 * 1024):
                output.write(chunk)
        with temporary.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest or temporary.stat().st_size != size:
            raise ValueError(f"Pinned shard checksum/size failed: {name}")
        temporary.rename(destination)
    with destination.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    print(name, "verified", size, flush=True)
    return {"name": name, "bytes": size, "sha256": digest}


if __name__ == "__main__":
    argparse.ArgumentParser(description="Download the four pinned shards of wikimedia/wikipedia 20231101.vi (about 730 MB) into runs/wiki-shards-v3 and verify their size and SHA-256.").parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(fetch, SHARDS))
    Path("runs/wiki-shards-v3/source.json").write_text(
        json.dumps(
            {"repository": "wikimedia/wikipedia", "revision": REVISION, "config": "20231101.vi", "files": records},
            indent=2,
        )
    )
