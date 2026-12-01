"""Build a bounded book-prose pilot; hold out whole books before chunking."""
from collections import Counter
from pathlib import Path
import hashlib, json, shutil
from data.book_prose import normalize_book, sentence_windows, reject_book_window
from data.prepare_continuation_prose import spans
from data.continuation_quality import normalized
from data.vi_tokenizer import load_text_tokenizer, encode_document
from train.common import file_hash, read_json, write_json

OUT = Path('outputs/continuation-books-v1b')
RAW = Path('runs/continuation-recovery-20261129/books-scout')
# Fixed before candidate training. Metadata and genres in the upstream corpus
# are noisy, so this is an explicit work selection, not a Goodreads classifier.
SELECTION = {
    'native': [40, 55, 209, 336, 1175, 1691, 2907, 3222, 3748, 4289, 4699, 4792,
               4865, 5216, 5231, 5670, 7889, 8016, 10330, 11915, 12544, 13434,
               13503, 14364, 14612, 14775, 15285, 15355, 15365],
    'translated': [9, 397, 504, 795, 1187, 1366, 1386, 2947, 4686, 5705, 11502,
                   12191, 13322, 15376],
}
HELDOUT = {'books_val': {2947, 14612, 5670}, 'books_test': {1187, 15355, 55}}


def main():
    OUT.mkdir(exist_ok=False)
    (OUT / 'splits').mkdir()
    (OUT / 'tokenizer').mkdir()
    receipt = read_json(RAW / 'receipt.json')
    assert file_hash(RAW / 'train.jsonl') == receipt['sha256']
    source = {r['id']: r for r in map(json.loads, (RAW / 'train.jsonl').read_text(encoding='utf-8').splitlines())}
    inventory = []
    groups = {'train': [], 'books_val': [], 'books_test': []}
    rejected = Counter()
    for kind, ids in SELECTION.items():
        for ident in ids:
            book_id = f'vn_{ident:06}'
            book = source[book_id]
            text = normalize_book(book['content'])
            split = next((s for s, members in HELDOUT.items() if ident in members), 'train')
            inventory.append({k: v for k, v in book.items() if k != 'content'} | {
                'split': split, 'cohort': kind, 'raw_sha256': hashlib.sha256(book['content'].encode()).hexdigest()})
            retained = []
            for start, end, body in sentence_windows(text):
                why = reject_book_window(body)
                if why:
                    rejected[why] += 1
                    continue
                retained.append(dict(id=f'{book_id}-{start}', text=body, group_id=book_id,
                    source='undertheseanlp/UVB-v0.1', revision=receipt['revision'], cohort=kind,
                    title=book['title'], author=book['author'], start=start, end=end))
            if split == 'train' and len(retained) > 500:
                rejected['book_balance_cap'] += len(retained) - 500
                retained.sort(key=lambda r: hashlib.sha256(('book-cap-19206:' + r['id']).encode()).hexdigest())
                retained = retained[:500]
            groups[split].extend(retained)
    del source
    old = read_json('outputs/continuation-prose-v2b/manifest.json')
    old_rows = {}
    for split in ['val', 'test', 'wiki_val']:
        old_rows[split] = [json.loads(s) for s in Path(old['split']['files'][split]['file']).read_text(encoding='utf-8').splitlines()]
    protected = set()
    for rows in [groups['books_val'], groups['books_test'], *old_rows.values()]:
        for row in rows: protected.update(spans(row['text']))
    for path in ['outputs/v3-expanded/splits/test.jsonl',
                 'dist/Mini-GPT-Nhom14-DeTai09-20261129-r5/outputs/v2-grouped/splits/val.jsonl',
                 'dist/Mini-GPT-Nhom14-DeTai09-20261129-r5/outputs/v2-grouped/splits/test.jsonl']:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            protected.update(spans(json.loads(line)['text']))
    spec = read_json('configs/continuation_eval.json')
    prefixes = [normalized(r['prompt']) for key in ['development', 'acceptance'] for r in spec[key]
                if len(normalized(r['prompt']).split()) >= 6]
    seen = set()
    train = []
    for row in groups['train']:
        key = normalized(row['text'])
        if key in seen: rejected['exact_duplicate'] += 1; continue
        if any(s in protected for s in spans(row['text'])):
            rejected['protected_32word_span'] += 1; continue
        if any(p in key for p in prefixes): rejected['evaluation_prefix'] += 1; continue
        seen.add(key)
        # The same deterministic initial-case augmentation as the prose pilot.
        if int(hashlib.sha256(row['id'].encode()).hexdigest()[:2], 16) % 2 == 0:
            row = {**row, 'text': row['text'][0].lower() + row['text'][1:]}
        train.append(row)
    tok_path = OUT / 'tokenizer/tokenizer.json'
    shutil.copyfile(old['tokenizer']['file'], tok_path)
    tok = load_text_tokenizer(tok_path)
    special = old['tokenizer']['special_token_ids']
    def targets(row): return len(encode_document(tok, row['text'], special)) - 1
    prose_tokens = sum(targets(r) for r in train)
    wiki = [json.loads(s) for s in Path('outputs/v3-expanded/splits/train.jsonl').read_text(encoding='utf-8').splitlines()]
    wiki.sort(key=lambda r: hashlib.sha256(('wiki-replay-1911:' + r['id']).encode()).hexdigest())
    replay = []; replay_tokens = 0
    for row in wiki:
        if replay_tokens >= prose_tokens / 4: break
        if any(s in protected for s in spans(row['text'])): continue
        if any(p in normalized(row['text']) for p in prefixes): continue
        replay.append({**row, 'source': 'v3-wikipedia-train', 'group_id': 'wiki-' + row['id']})
        replay_tokens += targets(row)
    datasets = {**old_rows, 'train': train + replay,
                'books_val': groups['books_val'], 'books_test': groups['books_test']}
    datasets['train'].sort(key=lambda r: hashlib.sha256(('mixed-order:' + r['id']).encode()).hexdigest())
    records = {}
    for split, rows in datasets.items():
        dest = OUT / f'splits/{split}.jsonl'
        with dest.open('x', encoding='utf-8', newline='\n') as f:
            for row in rows: f.write(json.dumps(row, ensure_ascii=False) + '\n')
        records[split] = dict(file=dest.as_posix(), sha256=file_hash(dest), articles=len(rows),
                              expected_targets_with_eos=sum(targets(r) for r in rows))
    manifest = dict(version='continuation-books-v1b', tokenizer={**old['tokenizer'], 'file': tok_path.as_posix()},
        batch_contract=old['batch_contract'], split={'files': records},
        design={'selection': 'selection.json', 'source_notice': 'source-notices.json',
                'validation': 'Original literary val retained for comparability; additional whole-book books_val.',
                'reserved': 'Both original test and books_test reserved; no model test selection.',
                'chunks': 'Contiguous normalized sentence spans, approximately 900 characters; no splicing across discarded spans.',
                'book_balance': 'At most 500 hash-selected windows per train book; held-out books complete after quality filters.',
                'synthetic_stories': False,
                'limitations': ['Metadata and OCR can contain errors; selected work labels are not an independent annotation.',
                    'Shared author style or characters can occur across different books; this is not author-held-out evaluation.',
                    'Exact/32-word decontamination is not semantic paraphrase decontamination.']})
    write_json(OUT / 'manifest.json', manifest)
    write_json(OUT / 'selection.json', inventory)
    write_json(OUT / 'audit.json', dict(rejected=dict(rejected), prose_targets=prose_tokens,
        wiki_replay_targets=replay_tokens, sources=dict(Counter(r.get('cohort') for r in train)),
        protected_32word_hashes=len(protected), eval_spec_sha256=file_hash('configs/continuation_eval.json'),
        raw_receipt=receipt, retained_books=len({r['group_id'] for r in train}), rows=records))
    write_json(OUT / 'source-notices.json', dict(books={**receipt,
        'dataset_card_license':'Apache-2.0 as declared by corpus maintainer; underlying book attribution retained, not a claim that all book texts are public domain.',
        'attribution':'Underthesea NLP; original authors and translators in selection.json; upstream source tmnam20/Vietnamese-Book-Corpus.',
        'use':'Local training research; no new public dataset/release upload in this experiment.'},
        wiki=read_json('outputs/continuation-prose-v2b/source-notices.json')['wiki']))
    shutil.copyfile(RAW / 'README.md', OUT / 'upstream-README.md')
    sample = sorted(train, key=lambda r: hashlib.sha256(('book-read-19205:' + r['id']).encode()).hexdigest())[:32]
    write_json(OUT / 'training-reading-sample.json', sample)
    print(json.dumps({'prose_targets': prose_tokens, 'wiki_targets': replay_tokens,
        'rows': {s: r['articles'] for s, r in records.items()}, 'rejected': dict(rejected)}, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
