"""Answer with the project's instruction-trained Mini-GPT, without retrieval."""

import argparse
from pathlib import Path
import sys

from inference.engine import InferenceEngine
from inference.instruction import answer_question
from train.common import write_json


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('question')
    preferred = Path('artifacts/models/gpt-instruction-v5')
    if not (preferred / 'bundle.json').exists():
        preferred = Path('artifacts/models/gpt-instruction-v4')
    p.add_argument('--bundle', type=Path, default=preferred)
    p.add_argument('--context', help='Optional text supplied directly by the user; no automatic lookup')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    try:
        result = answer_question(InferenceEngine(a.bundle, device=a.device), a.question, context=a.context)
    except (ValueError, OSError, RuntimeError) as error:
        p.exit(2, str(error) + '\n')
    print(result['answer'])
    if a.output:
        write_json(a.output, result)


if __name__ == '__main__':
    main()
