"""Collect small, immutable run records for the portable release."""
from pathlib import Path
import shutil

from train.common import file_hash, read_json, write_json


def main():
    destination=Path('outputs/quality-v3/evidence')
    destination.mkdir(parents=True,exist_ok=False)
    files={}
    for name in ('quality-v3','quality-v3-extended','quality-v3-extended-r2','quality-v3-plateau'):
        for path in sorted((Path('runs')/name).rglob('*')):
            if not path.is_file() or path.suffix not in ('.json','.jsonl','.log','.txt'):continue
            target=destination/path
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
            files[path.as_posix()]={'bytes':path.stat().st_size,'sha256':file_hash(path)}
    assert read_json('runs/quality-v3-plateau/progress.json')['status']=='completed'
    shutil.copyfile('runs/quality-v3-plateau/selection-lock.json','outputs/quality-v3/selection-lock.json')
    write_json(destination/'manifest.json',{'files':files,'scope':'Small run records; full optimizer checkpoints remain in runs on both workstations'})
    print(f'Collected {len(files)} evidence files')


if __name__=='__main__':main()
