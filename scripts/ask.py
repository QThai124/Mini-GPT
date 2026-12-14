"""Look up quoted Wikipedia passages locally, with source URLs and abstention."""

import argparse
from pathlib import Path
import sys

from inference.grounding import INDEX_ORDER, installed_reference
from inference.retrieval import ReferenceSearch
from train.common import write_json


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('question')
    p.add_argument('--index', type=Path, default=installed_reference() or INDEX_ORDER[0])
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    try:
        result = ReferenceSearch(a.index).search(a.question)
    except (ValueError, OSError) as e:
        p.exit(2, str(e) + '\n')
    print(result['text'])
    if a.output:
        write_json(a.output, result)


if __name__ == '__main__':
    main()
