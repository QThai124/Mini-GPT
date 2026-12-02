"""Restore the 100M corpus and verify every shard and restored file."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

PACKAGE = Path("datasets/diverse-vi-100m")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes project directory: {relative}")
    return path


def restore(project_root=Path("."), package=PACKAGE):
    source = local_path(project_root, package)
    receipt = json.loads((source / "distribution.json").read_bytes())
    if receipt["schema"] != 1:
        raise ValueError("Unsupported distribution schema")
    for record in receipt["files"]:
        target = local_path(project_root, record["target"])
        for part in record["parts"]:
            compressed = local_path(source, part["file"])
            if digest(compressed) != part["sha256"]:
                raise ValueError(f"Corrupt compressed part: {compressed}")
        if target.exists():
            if digest(target) != record["sha256"]:
                raise ValueError(f"Existing file differs: {target}")
            print("Verified", record["target"], flush=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            output = Path(temporary) / "restored"
            with output.open("wb") as destination:
                for part in record["parts"]:
                    with gzip.open(local_path(source, part["file"]), "rb") as stream:
                        shutil.copyfileobj(stream, destination, length=1024 * 1024)
            if output.stat().st_size != record["bytes"] or digest(output) != record["sha256"]:
                raise ValueError(f"Restored checksum differs: {target}")
            output.rename(target)
        print("Restored", record["target"], flush=True)
    print("READY", receipt["manifest"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--package", type=Path, default=PACKAGE)
    args = parser.parse_args()
    restore(args.project_root, args.package)
