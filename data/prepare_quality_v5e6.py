"""Rebalance repeated synthetic sources and replay natural Vietnamese continuations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import unicodedata

from data.instruction_dataset import encode_pair
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


def balanced_replay(rows, cap=12000):
    """Keep all real QA and legacy text; deterministically cap each synthetic source.

    Selection uses training content only. The existing validation/test never change.
    These are replay examples from already-learned tasks, not fresh unseen examples.
    """
    sources = defaultdict(list)
    for row in rows: sources[row.get('source', '')].append(row)
    selected = []
    for source, cases in sorted(sources.items()):
        if source == 'v4_train_replay' or all(r['kind'] in ('real_reading', 'translated_reading') for r in cases):
            selected.extend(cases)
        else:
            selected.extend(sorted(cases, key=lambda r: hashlib.sha256((r['prompt']+'\0'+r['response']).encode()).hexdigest())[:cap])
    return selected


def paragraph_pair(article, paragraph, tokenizer, special_ids, split):
    # No factual rewriting; make existing whitespace/NFC preprocessing explicit.
    text = unicodedata.normalize('NFC', ' '.join(paragraph.split()))
    if not 200 <= len(text) <= 1000: return None
    boundary = text.find(' ', 100)
    if boundary < 0 or len(text)-boundary < 80: return None
    prefix, suffix = text[:boundary], text[boundary:]
    try:
        encoded = encode_pair(tokenizer, prefix, suffix, 256, special_ids)
    except ValueError as error:
        if 'exceeds context' in str(error) or 'reserved control token' in str(error): return None
        raise
    return dict(group='wiki-language:'+article['id'], kind='language_replay', prompt=prefix, response=suffix,
        source='Wikipedia 20231101.vi natural continuation replay', article_id=article['id'],
        url=article['url'], title=article['title'], original_split=split,
        paragraph_sha256=hashlib.sha256(text.encode()).hexdigest(),
        preprocessing='NFC and collapsed whitespace only; complete paragraph, no answer-guided crop.',
        tokens=len(encoded['input_ids']))


def wiki_rows(path, split, limit, tokenizer, special_ids):
    articles = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]
    articles.sort(key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
    result, seen = [], set()
    for article in articles:
        paragraphs = article['text'].split('\n\n')
        paragraphs.sort(key=lambda s: hashlib.sha256(s.encode()).hexdigest())
        per_article = 0
        for paragraph in paragraphs:
            row = paragraph_pair(article, paragraph, tokenizer, special_ids, split)
            if row is None or row['paragraph_sha256'] in seen: continue
            seen.add(row['paragraph_sha256']); result.append(row); per_article += 1
            if len(result) == limit: return result
            if per_article == 4: break
    if not result: raise ValueError('No eligible natural paragraphs')
    return result  # Report the actual count if fewer complete paragraphs qualify.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5e6'))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    parent_path = Path('outputs/quality-v5e5/manifest.json'); parent = read_json(parent_path)
    wiki_path = Path('outputs/v3-expanded/manifest-256.json'); wiki = read_json(wiki_path)
    spec = parent['tokenizer']; tokenizer = load_text_tokenizer(spec['file'], expected_sha256=spec['sha256'])
    inventory, replay = {}, {}
    for split in ('train', 'val', 'test'):
        old = parent['split']['files'][split]; assert file_hash(old['file']) == old['sha256']
        rows = [json.loads(line) for line in Path(old['file']).read_text(encoding='utf-8').splitlines()]
        before = Counter(r.get('source', '') for r in rows)
        if split == 'train': rows = balanced_replay(rows)
        source = wiki['split']['files'][split]; assert file_hash(source['file']) == source['sha256']
        natural = wiki_rows(source['file'], split, 40000 if split == 'train' else 256, tokenizer, spec['special_token_ids'])
        replay[split] = dict(examples=len(natural), unique_articles=len({r['article_id'] for r in natural}),
            source_sha256=source['sha256'], source_counts_before=dict(before),
            source_counts_after=dict(Counter(r.get('source', '') for r in rows)))
        accepted, targets = [], 0
        for i, row in enumerate(rows + natural):
            # Natural suffixes already start with the original boundary space.
            row = dict(row, response=' ' + row['response'].lstrip())
            encoded = encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            targets += int((encoded['targets'] != -100).sum())
            accepted.append(dict(row, id=f'{split}:{i}', tokens=len(encoded['input_ids'])))
        random.Random(18201).shuffle(accepted); path = args.output/(split+'.jsonl')
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for row in accepted: stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        inventory[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(accepted),
            expected_targets_with_eos=targets, kinds=dict(Counter(r['kind'] for r in accepted)))
    design = {**parent['design'], 'revision_reason': '64-paragraph same-prefix validation probe found degraded native language likelihood after sequential instruction tuning; test natural continuation replay with less synthetic-source imbalance.',
        'natural_replay': 'Original v3 article splits, up to4 complete paragraphs/article. Plain-text prefix >=100characters; only continuation+EOS targeted. Maximum256 tokens for new paragraphs.',
        'replay_balance': 'All human/translated QA and v4 text replay retained; other sources capped12000 by deterministic training prompt hash. Report all counts.',
        'language_validation': 'Natural replay included in loss validation; generation evaluation remains exactly E5. Language retention measured separately, not scored by reference F1.',
        'limitations': parent['design']['limitations'] + ['Replayed Wikipedia is existing pretraining data, not new knowledge. Benefits to QA/general language remain unproven before training.',
            'Cap changes and natural replay are a combined product experiment, not an isolated causal ablation.']}
    write_json(args.output/'manifest.json', {**parent, 'version': 'v5e6-natural-language-replay',
        'split': {'files': inventory}, 'design': design, 'natural_replay': replay,
        'parent_manifest_sha256': file_hash(parent_path), 'wiki_manifest_sha256': file_hash(wiki_path),
        'source': {'instruction_parent': parent.get('source'), 'natural_replay': wiki['source']}})
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
