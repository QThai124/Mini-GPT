"""Prepare more unique book prose, with whole-work heldouts and audit records.

Requires pyarrow in the isolated corpus tooling environment. No training is
launched here. Raw shards must have immutable, verified download receipts.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from data.book_prose import normalize_book, sentence_windows
from data.expanded_book_prose import book_identity, book_split, reject_expanded_window
from data.continuation_quality import normalized
from data.prepare_continuation_prose import spans
from data.vi_tokenizer import load_text_tokenizer, encode_document
from train.common import file_hash, read_json, write_json


def read_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, default=Path('runs/continuation-recovery-20261129/books-expanded-raw'))
    parser.add_argument('--output', type=Path, default=Path('outputs/continuation-books-expanded-v1'))
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=False)
    (out/'splits').mkdir(); (out/'tokenizer').mkdir()
    previous = read_json('outputs/continuation-books-v1b/manifest.json')
    rejected = Counter(); inventory = []; receipts = []; groups = {}
    # Split identity is assigned before paragraph selection. Duplicate exports
    # of a title/author never get different splits; choose the first shard row.
    for shard in sorted(args.raw.glob('*.parquet')):
        receipt = read_json(shard.with_suffix('.receipt.json'))
        assert file_hash(shard) == receipt['sha256'] and shard.stat().st_size == receipt['bytes']
        receipts.append(receipt)
        for row_number, source in enumerate(pq.read_table(shard).to_pylist()):
            text = normalize_book(source['text'])
            identity = book_identity(text)
            if identity is None: rejected['unrecognized_header'] += 1; continue
            group_id, attribution = identity
            if group_id in groups: rejected['duplicate_title_author'] += 1; continue
            rows = []
            for start, end, body in sentence_windows(text):
                reason = reject_expanded_window(body)
                if reason: rejected[reason] += 1; continue
                rows.append(dict(id=f'expanded-{group_id[:16]}-{start}', group_id=group_id,
                    text=body, source=receipt['repository'], revision=receipt['revision'],
                    shard=receipt['path'], source_row=row_number, attribution=attribution,
                    start=start, end=end))
            # Bound contribution per work, including heldouts. Hash selection
            # does not favor the first chapters of long novels.
            rows.sort(key=lambda r: hashlib.sha256(('expanded-cap-19210:'+r['id']).encode()).hexdigest())
            rejected['book_cap'] += max(0, len(rows)-300)
            rows = rows[:300]
            if not rows: rejected['no_usable_windows'] += 1; continue
            split = book_split(group_id)
            groups[group_id] = dict(split=split, rows=rows)
            inventory.append(dict(group_id=group_id, attribution=attribution, split=split,
                shard=receipt['path'], source_row=row_number, windows=len(rows),
                normalized_source_sha256=hashlib.sha256(text.encode()).hexdigest()))
        print('SOURCE_SCANNED', shard.name, 'groups', len(groups), flush=True)

    old_splits = {s: list(read_rows(r['file'])) for s,r in previous['split']['files'].items() if s != 'train'}
    protected = set()
    for rows in old_splits.values():
        for row in rows: protected.update(spans(row['text']))
    # Hash-only access for decontamination, never model selection on test data.
    for path in ['outputs/v3-expanded/splits/test.jsonl',
                 'dist/Mini-GPT-Nhom14-DeTai09-20261129-r5/outputs/v2-grouped/splits/val.jsonl',
                 'dist/Mini-GPT-Nhom14-DeTai09-20261129-r5/outputs/v2-grouped/splits/test.jsonl']:
        for row in read_rows(path): protected.update(spans(row['text']))

    # Entire source work is excluded if a selected window matches any old
    # heldout span. This also prevents old validation works becoming new train.
    excluded = set()
    for gid, group in groups.items():
        if any(any(s in protected for s in spans(row['text'])) for row in group['rows']):
            excluded.add(gid)
    rejected['works_overlapping_old_heldout'] = len(excluded)
    for gid in excluded: del groups[gid]

    # Existing train books cannot become genuinely unseen new heldouts. If a
    # proposed heldout overlaps any previously trained book, exclude it.
    heldout_spans = set()
    for group in groups.values():
        if group['split'] != 'train':
            for row in group['rows']: heldout_spans.update(spans(row['text']))
    seen_heldout_spans = set()
    for row in read_rows(previous['split']['files']['train']['file']):
        seen_heldout_spans.update(s for s in spans(row['text']) if s in heldout_spans)
    additionally_excluded = set()
    for gid, group in groups.items():
        if group['split'] != 'train' and any(any(s in seen_heldout_spans for s in spans(r['text'])) for r in group['rows']):
            additionally_excluded.add(gid)
    for gid in additionally_excluded: del groups[gid]
    excluded.update(additionally_excluded)
    rejected['new_heldouts_seen_in_old_train'] = len(additionally_excluded)

    datasets = {**old_splits, 'expanded_val': [], 'expanded_test': [], 'train': []}
    for group in groups.values():
        if group['split'] != 'train': datasets[group['split']].extend(group['rows'])
    assert datasets['expanded_val'] and datasets['expanded_test']
    # Do not keep two new heldout works sharing a 32-word span. Conservative
    # whole-work exclusion also handles alternate titles and collections.
    val_spans = {s for row in datasets['expanded_val'] for s in spans(row['text'])}
    test_overlap = {row['group_id'] for row in datasets['expanded_test'] if any(s in val_spans for s in spans(row['text']))}
    datasets['expanded_test'] = [r for r in datasets['expanded_test'] if r['group_id'] not in test_overlap]
    excluded.update(test_overlap)
    rejected['new_test_works_overlapping_new_val'] = len(test_overlap)
    for split in ['expanded_val','expanded_test']:
        for row in datasets[split]: protected.update(spans(row['text']))
    spec = read_json('configs/continuation_eval.json')
    prefixes = [normalized(c['prompt']) for key in ['development','acceptance'] for c in spec[key]
                if len(normalized(c['prompt']).split()) >= 6]
    seen = set()
    for gid, group in groups.items():
        if group['split'] != 'train': continue
        if any(any(s in protected for s in spans(r['text'])) for r in group['rows']):
            rejected['train_works_overlapping_new_heldout'] += 1; excluded.add(gid); continue
        for row in group['rows']:
            key = normalized(row['text'])
            digest = hashlib.sha256(key.encode()).digest()
            if digest in seen: rejected['exact_window_duplicate'] += 1; continue
            if any(p in key for p in prefixes): rejected['evaluation_prefix'] += 1; continue
            seen.add(digest)
            if int(hashlib.sha256(row['id'].encode()).hexdigest()[:2],16)%2==0:
                row = {**row,'text':row['text'][0].lower()+row['text'][1:]}
            datasets['train'].append(row)
    print('DECONTAMINATED', len(datasets['train']), 'book windows', flush=True)
    tok_path=out/'tokenizer/tokenizer.json'; shutil.copyfile(previous['tokenizer']['file'],tok_path)
    tok=load_text_tokenizer(tok_path); special=previous['tokenizer']['special_token_ids']
    def targets(row): return len(encode_document(tok,row['text'],special))-1
    prose_tokens=sum(targets(row) for row in datasets['train'])
    wiki=list(read_rows('outputs/v3-expanded/splits/train.jsonl'))
    wiki.sort(key=lambda r:hashlib.sha256(('wiki-replay-1911:'+r['id']).encode()).hexdigest())
    replay_tokens=0
    for row in wiki:
        if replay_tokens>=prose_tokens/4:break
        if any(s in protected for s in spans(row['text'])):continue
        if any(p in normalized(row['text']) for p in prefixes):continue
        replay_tokens+=targets(row)
        datasets['train'].append({**row,'source':'v3-wikipedia-train','group_id':'wiki-'+row['id']})
    datasets['train'].sort(key=lambda r:hashlib.sha256(('mixed-order:'+r['id']).encode()).hexdigest())
    records={}
    for split,rows in datasets.items():
        dest=out/f'splits/{split}.jsonl'
        with dest.open('x',encoding='utf-8',newline='\n') as writer:
            for row in rows:writer.write(json.dumps(row,ensure_ascii=False)+'\n')
        records[split]=dict(file=dest.as_posix(),sha256=file_hash(dest),articles=len(rows),
            expected_targets_with_eos=sum(targets(r) for r in rows))
        print('SPLIT',split,records[split]['expected_targets_with_eos'],flush=True)
    manifest=dict(version=out.name,tokenizer={**previous['tokenizer'],'file':tok_path.as_posix()},
        batch_contract=previous['batch_contract'],split={'files':records},design={
            'purpose':'Unique-text scale diagnostic; no semantic quality inferred from automatic filters.',
            'grouping':'Normalized title/author header; duplicate headers removed before split.',
            'cap':300,'book_split_seed':'expanded-books-split-19210','wiki_fraction_target':.2,
            'chunks':'Contiguous sentence slices; initial-case augmentation on deterministic half of train.',
            'decontamination':'Whole-work exclusion on any selected-window 32-word overlap with heldouts; exact train-window dedup.',
            'limitations':['No semantic or complete near-duplicate proof. Some OCR errors can remain.',
                'Shared characters/authors across works are possible; no author-heldout claim.',
                'Training may still fail. Acceptance and model tests remain reserved.']})
    write_json(out/'manifest.json',manifest)
    for row in inventory:row['excluded']=row['group_id'] in excluded
    write_json(out/'selection.json',inventory)
    write_json(out/'audit.json',dict(rejected=dict(rejected),prose_targets=prose_tokens,wiki_targets=replay_tokens,
        rows=records,receipts=receipts,groups_by_split={s:len({r['group_id'] for r in rows if r.get('source')!='v3-wikipedia-train'}) for s,rows in datasets.items() if s in ['train','expanded_val','expanded_test']},
        evaluation_spec_sha256=file_hash('configs/continuation_eval.json'),protected_spans=len(protected)))
    write_json(out/'source-notices.json',dict(receipts=receipts,notice='Original book/author headers in selection.json; original source notices retained in immutable raw files. Upstream corpus card provides no license. Local research preparation only, no public dataset or release redistribution.',wiki=read_json('outputs/continuation-prose-v2b/source-notices.json')['wiki']))
    reading=sorted([r for r in datasets['train'] if r['source']!='v3-wikipedia-train'],
        key=lambda r:hashlib.sha256(('expanded-reading-19210:'+r['id']).encode()).hexdigest())[:48]
    write_json(out/'training-reading-sample.json',reading)
    print('PREPARATION_FINISHED',prose_tokens,replay_tokens,flush=True)


if __name__=='__main__':main()
