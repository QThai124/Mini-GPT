"""Build a provenance-preserving, balanced definition instruction experiment."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from data.instruction_dataset import encode_pair
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


CORE = {
    'Hà Nội',
    'Việt Nam',
    'Trí tuệ nhân tạo',
    'Mặt Trời',
    'Máy tính',
    'Tiếng Việt',
    'Toán học',
    'Vật lý',
    'Hóa học',
    'Sinh học',
    'Lịch sử',
    'Địa lý',
    'Internet',
    'Trái Đất',
    'Mặt Trăng',
    'Nước',
    'Oxy',
    'Cacbon',
    'Quang hợp',
    'Điện',
    'Năng lượng',
    'Tế bào',
    'Nguyên tử',
    'Phân tử',
    'Hệ Mặt Trời',
    'Lực hấp dẫn',
    'Carbon',
    'Vật lí',
    'Hấp dẫn',
}


def normalized(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def first_definition(row):
    title = row['title'].strip()
    if not 2 <= len(title) <= 65 or len(title.split()) > 8 or re.search(r'\d|[():/]', title):
        return None
    text = row['text'].split('\n')[0]
    # Remove explanatory parentheses without inventing a replacement assertion.
    for _ in range(8):
        cleaned = re.sub(r'\([^()]*\)', '', text)
        if cleaned == text:
            break
        text = cleaned
    if '(' in text or ')' in text:
        return None
    sentence = re.split(r'(?<=[.!?])\s+', ' '.join(text.split()))[0]
    sentence = re.sub(r'\s+([,.;:])', r'\1', sentence)
    sentence = re.sub(r'\b(các|những|một)\s+\1\b', r'\1', sentence)
    if title.casefold() not in sentence[:200].casefold() or ' là ' not in sentence[:200]:
        return None
    if not 60 <= len(sentence) <= 650 or sentence[-1:] not in '.!?':
        return None
    if any(
        x in sentence.casefold()
        for x in ('có thể đề cập', 'định hướng', 'danh sách', 'hiện nay', 'hiện tại', 'hiện đang', 'đương kim')
    ):
        return None
    tail = sentence.split(' là ', 1)[1]
    category = (
        'species'
        if re.search(r'\bloài\b|\bchi thực vật\b', tail[:100])
        else (
            'places'
            if re.search(r'\bxã\b|\bhuyện\b|\bđô thị\b|\blàng\b', tail[:100])
            else (
                'people'
                if re.search(
                    r'cầu thủ|chính trị gia|diễn viên|ca sĩ|vận động viên|chính khách|nghệ sĩ|nhạc sĩ|họa sĩ|chuyên gia|nhà văn|nhà thơ|nhà hoạt động|nhà khoa học|nhà toán học|tướng lĩnh|nhà báo|người mẫu|tay vợt|nhân vật',
                    tail[:100],
                )
                else 'media' if re.search(r'bộ phim|bài hát|album|trò chơi', tail[:100]) else 'general'
            )
        )
    )
    return {
        'article_id': str(row['id']),
        'title': title,
        'url': row['url'],
        'response': sentence,
        'category': category,
        'template': normalized(' '.join(tail.split()[:6])),
        'group': digest(normalized(tail)),
    }


def formatted(question, context=None):
    return (f'Đoạn văn: {context}\n' if context else '') + f'Câu hỏi: {question}\nTrả lời:'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('outputs/instruction-v4-balanced'))
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    tokenizer_spec = read_json('outputs/v3-expanded/manifest-256.json')['tokenizer']
    tok = load_text_tokenizer(tokenizer_spec['file'], expected_sha256=tokenizer_spec['sha256'])
    special = tokenizer_spec['special_token_ids']
    context_length = 256
    seen_ids, excluded_ids, excluded_text = set(), set(), set()
    for version in ('v2-grouped', 'v3-expanded'):
        for split in ('train', 'val', 'test'):
            path = Path('outputs') / version / 'splits' / (split + '.jsonl')
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    (seen_ids if split == 'train' else excluded_ids).add(str(row['id']))
                    if split != 'train':
                        for sentence in re.split(r'(?<=[.!?])\s+|\n+', row['text']):
                            if len(sentence) >= 80:
                                excluded_text.add(normalized(sentence))
    candidates = []
    rejects = Counter()
    with a.corpus.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if str(row['id']) in excluded_ids:
                rejects['old_holdout_id'] += 1
                continue
            item = first_definition(row)
            if item is None:
                rejects['quality_rule'] += 1
                continue
            if normalized(item['response']) in excluded_text:
                rejects['old_holdout_sentence'] += 1
                continue
            n = len(tok.encode(' ' + item['response']).ids)
            if not 12 <= n <= 100:
                rejects['answer_token_budget'] += 1
                continue
            item['previous_train_id'] = item['article_id'] in seen_ids
            candidates.append(item)
    # Entire normalized definition groups stay together; duplicates keep one source.
    seen_groups = {r['group'] for r in candidates if r['previous_train_id']}
    groups = set()
    categories = Counter()
    templates = Counter()
    selected = []
    caps = {'species': 500, 'places': 1200, 'people': 1200, 'media': 1200, 'general': 9000}
    candidates.sort(key=lambda r: (r['title'] not in CORE, digest('select-v4:' + r['article_id'])))
    for item in candidates:
        if item['group'] in groups:
            rejects['duplicate_definition_tail'] += 1
            continue
        core = item['title'] in CORE
        if not core and (categories[item['category']] >= caps[item['category']] or templates[item['template']] >= 30):
            rejects['balancing_cap'] += 1
            continue
        groups.add(item['group'])
        categories[item['category']] += 1
        templates[item['template']] += 1
        bucket = int(digest('split-v4:' + item['group'])[:8], 16) % 100
        item['split'] = (
            'train' if item['group'] in seen_groups or core or bucket < 90 else 'val' if bucket < 95 else 'test'
        )
        selected.append(item)
    docs = {name: [r for r in selected if r['split'] == name] for name in ('train', 'val', 'test')}
    assert all(docs.values())
    assert not any(r['previous_train_id'] for k in ('val', 'test') for r in docs[k])
    rows = defaultdict(list)
    suites = defaultdict(list)

    def record(item, kind, question, other=None):
        context = None
        if other is not None:
            pair = [item['response'], other['response']]
            if int(digest(item['article_id'])[-1], 16) % 2:
                pair.reverse()
            context = ' '.join(pair)
        r = {k: item[k] for k in ('article_id', 'title', 'url', 'group', 'category', 'previous_train_id')}
        r.update(
            kind=kind,
            prompt=formatted(question, context),
            response=' ' + item['response'],
            context_article_ids=[item['article_id'], other['article_id']] if other else [],
        )
        try:
            encode_pair(tok, r['prompt'], r['response'], context_length, special)
        except ValueError:
            rejects['full_example_token_budget'] += 1
            return None
        return r

    for split, items in docs.items():
        items.sort(key=lambda r: digest('order-v4:' + r['article_id']))
        for i, item in enumerate(items):
            questions = [f"{item['title']} là gì?", f"Giải thích ngắn gọn về {item['title']}."]
            if split != 'train':
                questions = [f"Nêu định nghĩa của {item['title']}."]
            for q in questions:
                row = record(item, 'closed_book_definition', q)
                if row:
                    rows[split].append(row)
            other = items[(i + 17) % len(items)]
            if other['article_id'] == item['article_id']:
                continue
            row = record(item, 'reading_definition', f"Theo đoạn văn, {item['title']} là gì?", other)
            if row:
                rows[split].append(row)
                if split in ('val', 'test'):
                    suites[split + '_reading'].append(row)
    # Seen-knowledge paraphrases are explicitly not held-out factual knowledge.
    train_items = sorted(docs['train'], key=lambda r: digest('knowledge-eval-v4:' + r['article_id']))
    for split, subset in (('val', train_items[:96]), ('test', train_items[96:224])):
        for item in subset:
            q = (
                f"Bạn có thể cho biết {item['title']} là gì không?"
                if split == 'val'
                else f"Cho tôi biết {item['title']} là gì."
            )
            row = record(item, 'known_fact_unseen_question', q)
            if row:
                suites[split + '_known'].append(row)
    for split in ('val', 'test'):
        suites[split + '_reading'] = sorted(
            suites[split + '_reading'], key=lambda r: digest('eval:' + r['article_id'])
        )[: 96 if split == 'val' else 128]
        assert len(suites[split + '_reading']) >= 64
    a.output.mkdir(parents=True)
    split_records = {}
    for split in ('train', 'val', 'test'):
        path = a.output / 'splits' / (split + '.jsonl')
        path.parent.mkdir(exist_ok=True)
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for row in rows[split]:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        targets = sum(
            int((encode_pair(tok, r['prompt'], r['response'], context_length, special)['targets'] != -100).sum())
            for r in rows[split]
        )
        split_records[split] = {
            'file': path.as_posix(),
            'sha256': file_hash(path),
            'examples': len(rows[split]),
            'articles': len(docs[split]),
            'expected_targets_with_eos': targets,
            'kinds': dict(Counter(r['kind'] for r in rows[split])),
        }
    suite_hashes = {}
    for name, items in suites.items():
        path = a.output / 'evaluation' / (name + '.json')
        write_json(path, items)
        suite_hashes[name] = {'file': path.as_posix(), 'sha256': file_hash(path), 'examples': len(items)}
    write_json(
        a.output / 'manifest.json',
        {
            'version': 'v4-definition-instruction',
            'task': 'answer_only_instruction',
            'tokenizer': tokenizer_spec,
            'batch_contract': {'context_length': 256, 'target_ignore_index': -100},
            'split': {'files': split_records},
            'source': {
                'file': str(a.corpus),
                'sha256': file_hash(a.corpus),
                'wikipedia_revision': '859a94672c6c0a0cfd1c19c5506d02e0e4604cda',
                'date': '2023-11-01',
                'derivation': 'First definition sentence; parenthetical asides removed; mechanically generated question templates',
            },
            'evaluation': suite_hashes,
            'limitations': [
                'Not human-authored QA',
                'Reading task selects a definition from two supplied definitions',
                'Known-fact paraphrase evaluation contains facts present in training; not unseen-knowledge accuracy',
                'Article-ID holdout does not prove no semantic overlap with old pretraining',
            ],
        },
    )
    write_json(
        a.output / 'audit.json',
        {
            'candidate_definitions': len(candidates),
            'selected_articles': len(selected),
            'categories': dict(categories),
            'max_template_articles': max(templates.values()),
            'rejections': dict(rejects),
            'old_holdout_ids_excluded': len(excluded_ids),
            'val_test_previous_train_ids': 0,
            'definition_groups_disjoint': len(groups) == len(selected),
            'core_titles_present': sorted(r['title'] for r in selected if r['title'] in CORE),
            'core_titles_missing': sorted(CORE - {r['title'] for r in selected}),
            'split': split_records,
        },
    )
    print(
        json.dumps(
            {'split': split_records, 'categories': dict(categories), 'evaluation': suite_hashes},
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
