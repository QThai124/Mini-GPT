"""Explicit user-triggered exports with collision-safe filenames."""
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4


def suggested_result_path(*, folder=Path('results'), kind='completion'):
    if kind not in ('completion','reference'):raise ValueError('Unknown result kind')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    return (folder/f'{kind}-{datetime.now().strftime("%Y%m%d-%H%M%S")}-{uuid4().hex[:8]}.json').resolve()


def save_result(result, *, folder=Path('results'), kind='completion'):
    payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    path=suggested_result_path(folder=folder,kind=kind)
    with path.open('x',encoding='utf-8') as output:output.write(payload)
    return path.resolve()
