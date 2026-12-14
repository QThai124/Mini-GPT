"""Explicit user-triggered exports with collision-safe filenames."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4


def suggested_result_path(*, folder=Path('results'), kind='completion'):
    if kind not in ('completion', 'reference'):
        raise ValueError('Unknown result kind')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return (folder / f'{kind}-{datetime.now().strftime("%Y%m%d-%H%M%S")}-{uuid4().hex[:8]}.json').resolve()
