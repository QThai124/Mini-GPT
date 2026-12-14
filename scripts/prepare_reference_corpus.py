"""Extract attributed article introductions for offline reference search only."""

import argparse
import hashlib
import json
from pathlib import Path

from data.clean_vi_wikipedia import clean_text, RESIDUAL_WIKI
from data.prepare_expanded_dataset import END_SECTIONS, normalized, paragraphs


def introduction(raw):
    cleaned, _ = clean_text(raw)
    chosen = []
    for paragraph in paragraphs(cleaned):
        if normalized(paragraph).strip(' =:') in END_SECTIONS:
            break
        if len(paragraph) < 120 or RESIDUAL_WIKI.search(paragraph):
            continue
        if paragraph.startswith(('|', '*', '#', '!')):
            continue
        if sum(c.isalpha() for c in paragraph) / len(paragraph) < 0.6:
            continue
        chosen.append(paragraph)
        if len(chosen) >= 3 or sum(map(len, chosen)) >= 2500:
            break
    return '\n\n'.join(chosen)


def main():
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shards', type=Path, required=True)
    p.add_argument('--exclude', type=Path, nargs='*', default=[])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    excluded = {
        str(json.loads(line)['id']) for path in a.exclude for line in path.read_text(encoding='utf-8').splitlines()
    }
    count = 0
    scanned = 0
    filename = a.output / 'articles.jsonl'
    with filename.open('w', encoding='utf-8', newline='\n') as output:
        for shard in sorted(a.shards.glob('*.parquet')):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=1024, columns=['id', 'title', 'url', 'text']):
                for row in batch.to_pylist():
                    scanned += 1
                    if row['id'] in excluded or len(row['text']) < 500:
                        continue
                    text = introduction(row['text'])
                    if len(text) < 300:
                        continue
                    row['text'] = text
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
                    count += 1
            print(shard.name, count, flush=True)
    meta = {
        'purpose': 'reference_retrieval_only_not_model_training_or_evaluation',
        'source': json.loads((a.shards / 'source.json').read_text()),
        'scanned': scanned,
        'articles': count,
        'excluded_v3_holdout_ids': len(excluded),
        'extraction': 'First three prose paragraphs, stop at reference sections; at least 300 characters total',
        'sha256': hashlib.file_digest(filename.open('rb'), 'sha256').hexdigest(),
    }
    (a.output / 'source.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
