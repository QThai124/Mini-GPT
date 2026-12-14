"""Negative control for the lục bát metric: cut ordinary prose into
consecutive 6- and 8-syllable pairs and score them with the same rules.

Each record contributes non-overlapping 14-syllable windows; a remainder
shorter than 14 syllables is dropped. Prose is not written in verse, so the
pass rate shows how often the rules are met by chance.
"""

import argparse
import json
from pathlib import Path

from evaluate.luc_bat import summarise, syllables


def prose_pairs(texts):
    pairs = []
    for text in texts:
        words = syllables(text)
        for start in range(0, len(words) - 13, 14):
            pairs.append((' '.join(words[start : start + 6]), ' '.join(words[start + 6 : start + 14])))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('records', type=Path, help='JSONL with a text (or content) field per row')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    texts = []
    for line in args.records.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            texts.append(row.get('text') or row.get('content') or '')
    summary = summarise(prose_pairs(texts))
    summary = {'source': args.records.as_posix(), 'records': len(texts), **summary}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
