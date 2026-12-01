"""Prepare additional Wikipedia prose; preserve all prior corpora and evaluation."""
import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
import re
import shutil
import unicodedata

from data.prepare_expanded_dataset import clean_prose, normalized, paragraph_hashes, split_connected
from data.vi_tokenizer import load_text_tokenizer, encode_document


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)

MASK = (1 << 64) - 1
BASE = 1000003
IMAGE_CAPTION = re.compile(r'^(?:nhỏ|thumb|thumbnail|khung|frame|frameless|trái|phải|left|right)\s*\|', re.IGNORECASE)


def additional_prose(text):
    # Plain-text Wikipedia dumps can retain image-option prefixes after markup
    # removal. Exclude those caption lines, preserving all remaining sentences.
    text = '\n'.join(line for line in text.splitlines() if not IMAGE_CAPTION.match(line.lstrip()))
    cleaned = clean_prose(text)
    if cleaned is None: return None
    lines = [line for line in cleaned.splitlines() if not IMAGE_CAPTION.match(line.lstrip())]
    return clean_prose('\n'.join(lines))


def normalized_words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFC', text).casefold())


def window_hashes(text, width=24):
    """Stable rolling hashes; matches ignore case, whitespace and punctuation.

    A hash collision can only discard extra prose, never admit a matching span.
    No answer text or model predictions influence the filter.
    """
    words = normalized_words(text)
    if width < 1:
        raise ValueError('Window width must be positive')
    if len(words) < width:
        return
    values = [int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), 'big') for w in words]
    power = pow(BASE, width-1, 1 << 64)
    value = 0
    for token in values[:width]: value = (value*BASE + token) & MASK
    yield value
    for i in range(width, len(values)):
        value = ((value-values[i-width]*power)*BASE + values[i]) & MASK
        yield value


def protected_contexts(rows):
    """Use provided evaluation contexts and plain-text continuations, not labels for QA."""
    for row in rows:
        if row.get('kind') == 'language_replay':
            yield row['prompt'] + row['response']
        elif row['prompt'].startswith('Đoạn văn: '):
            yield row['prompt'][len('Đoạn văn: '):].split('\nCâu hỏi:', 1)[0]


def exclusion_reason(row, old_ids, old_paragraphs, evaluation_windows):
    if str(row.get('id')) in old_ids: return 'existing_article', None
    if not all(isinstance(row.get(k), str) and row[k] for k in ('id', 'url', 'title', 'text')):
        return 'invalid', None
    if len(row['text']) < 1200: return 'short_raw', None
    text = additional_prose(row['text'])
    if text is None: return 'filtered_prose', None
    if paragraph_hashes(text) & old_paragraphs: return 'existing_long_paragraph', None
    if any(h in evaluation_windows for h in window_hashes(text)):
        return 'instruction_eval_24word_overlap', None
    return None, text


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shards', type=Path, required=True)
    parser.add_argument('--existing-root', type=Path, required=True)
    parser.add_argument('--instruction-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5e7-corpus'))
    parser.add_argument('--byte-budget', type=int, default=600000000)
    parser.add_argument('--max-articles', type=int, default=80000)
    args = parser.parse_args()
    if args.byte_budget <= 0 or args.max_articles <= 0: raise ValueError('Budgets must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    source = read_json(args.shards/'source.json')
    old_ids, old_paragraphs = set(), set()
    prior = []
    for relative in ('outputs/v2-grouped/manifest.json', 'outputs/v3-expanded/manifest-256.json'):
        path = args.existing_root/relative
        manifest = read_json(path)
        prior.append(dict(manifest=relative, sha256=file_hash(path)))
        for spec in manifest['split']['files'].values():
            path = args.existing_root/spec['file']
            assert file_hash(path) == spec['sha256']
            for line in path.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                old_ids.add(str(row['id'])); old_paragraphs.update(paragraph_hashes(row['text']))
    # Every prior v2/v3 split is protected, not only their validation/test splits.
    instruction = args.instruction_root/'outputs/quality-v5e6/manifest.json'
    instruction_manifest = read_json(instruction)
    eval_windows = set()
    for split in ('val', 'test'):
        spec = instruction_manifest['split']['files'][split]
        path = args.instruction_root/spec['file']
        assert file_hash(path) == spec['sha256']
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        for text in protected_contexts(rows): eval_windows.update(window_hashes(text))
    design = dict(source=source, prior_manifests=prior,
        protected_instruction_manifest_sha256=file_hash(instruction), byte_budget=args.byte_budget,
        max_articles=args.max_articles, rank='SHA256(e7-prose:18201:<article-id>)',
        split='Existing split_connected: long-paragraph/normalized-lead connected components, v3-split:1729 group hash,96/2/2 target.',
        tokenizer='Frozen original v3 native tokenizer, no new vocabulary.',
        evaluation_policy='No model evaluation on test before selection lock.',
        limitations=['This is corpus preparation, not training or product acceptance.',
            'Exact normalized24word and long-paragraph exclusion does not guarantee absence of semantic overlap.',
            'Short phrases, facts and article topics can still overlap; no broad contamination-free claim.',
            'Image-option caption lines are removed; some awkward source translations and empty markup parentheses may remain.',
            'The byte budget may exceed the target by one complete article; no answer-guided cropping.'])
    write_json(args.output/'design.json', design)
    counts, pool, seen_ids = Counter(), [], set()
    expected = {r['name']: r for r in source['files']}
    assert {p.name for p in args.shards.glob('*.parquet')} == set(expected)
    for name in sorted(expected):
        shard = args.shards/name
        assert shard.stat().st_size == expected[name]['bytes'] and file_hash(shard) == expected[name]['sha256']
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=256, columns=['id','url','title','text']):
            for row in batch.to_pylist():
                counts['scanned'] += 1
                if row['id'] in seen_ids:
                    counts['duplicate_id'] += 1; continue
                seen_ids.add(row['id'])
                rank = int(hashlib.sha256(f'e7-prose:18201:{row["id"]}'.encode()).hexdigest(), 16)
                if len(pool) >= args.max_articles and rank >= -pool[0][0]:
                    counts['outside_low_hash_pool'] += 1; continue
                reason, text = exclusion_reason(row, old_ids, old_paragraphs, eval_windows)
                if reason:
                    counts[reason] += 1; continue
                row = dict(row, text=text)
                entry = (-rank, row['id'], row)
                if len(pool) == args.max_articles: heapq.heapreplace(pool, entry)
                else: heapq.heappush(pool, entry)
        print(name, 'scanned', counts['scanned'], 'pool', len(pool), flush=True)
    selected, size, seen_bodies = [], 0, set()
    for _, _, row in sorted(pool, key=lambda entry: -entry[0]):
        body_hash = hashlib.sha256(normalized(row['text']).encode()).hexdigest()
        if body_hash in seen_bodies:
            counts['duplicate_selected_body'] += 1
            continue
        seen_bodies.add(body_hash)
        selected.append(row); size += len(row['text'].encode())
        if size >= args.byte_budget: break
    splits, audit = split_connected(selected)
    assert all(splits.values()) and audit['largest_group_articles'] < len(selected)*.1
    tok_spec = manifest['tokenizer']
    tokenizer_path = args.output/'tokenizer/tokenizer.json'
    tokenizer_path.parent.mkdir()
    shutil.copyfile(args.existing_root/tok_spec['file'], tokenizer_path)
    assert file_hash(tokenizer_path) == tok_spec['sha256']
    tokenizer = load_text_tokenizer(tokenizer_path, expected_sha256=tok_spec['sha256'])
    (args.output/'splits').mkdir()
    inventory = {}
    for split, rows in splits.items():
        assert not {r['id'] for r in rows} & old_ids
        path = args.output/f'splits/{split}.jsonl'
        targets = 0
        with path.open('x', encoding='utf-8', newline='\n') as f:
            for row in rows:
                assert not any(h in eval_windows for h in window_hashes(row['text']))
                targets += len(encode_document(tokenizer,row['text'],tok_spec['special_token_ids']))-1
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
        inventory[split] = dict(file=path.as_posix(),sha256=file_hash(path),articles=len(rows),
            expected_targets_with_eos=targets,text_bytes_utf8=sum(len(r['text'].encode()) for r in rows))
        print(split, inventory[split], flush=True)
    audit.update(counts=dict(counts),existing_article_ids=len(old_ids),protected_long_paragraphs=len(old_paragraphs),
        protected_instruction_windows=len(eval_windows),existing_overlap_ids=0,instruction_eval_24word_matches=0)
    write_json(args.output/'audit.json',audit)
    for context in (256,512):
        write_json(args.output/f'manifest-{context}.json',dict(version=f'{args.output.name}-c{context}',
            source=manifest['source'],selection=design,split=dict(seed=1729,files=inventory,audit='audit.json'),
            tokenizer={**tok_spec,'file':tokenizer_path.as_posix()},
            batch_contract=dict(context_length=context,target_ignore_index=-100,padding_side='right')))


if __name__ == '__main__': main()
