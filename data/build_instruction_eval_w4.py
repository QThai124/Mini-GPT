"""Held-out definition questions for comparing instruction models tuned from different base GPTs.

Every probe article and every question template is new relative to the balanced, diverse and
robust instruction rounds. The test groups separate what the base model read in pretraining
from what instruction tuning taught:

- known: definitions from the robust instruction train set, asked with new templates;
- reading: articles held out of every pretraining and instruction set (v3 val/test), answered
  from a supplied passage of two definitions;
- pretrain: articles in both the v3 and the v4-wiki-r3 train splits and in no instruction set,
  asked closed book;
- v4only: articles only in the v4-wiki-r3 train split, asked closed book. A v4 base has read
  them and a v3 base has not, so this group is diagnostic only.

val_pretrain mirrors the pretrain group for checking the scoring before the test is opened.
natural holds fixed questions that are generated and read, never scored.
"""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from data.instruction_dataset import encode_pair
from data.prepare_instruction_dataset import CORE, digest, first_definition, formatted
from data.prepare_robust_instruction_dataset import TEST_TEMPLATES as ROBUST_TEST
from data.prepare_robust_instruction_dataset import TRAIN_TEMPLATES as ROBUST_TRAIN
from data.prepare_robust_instruction_dataset import VAL_TEMPLATES as ROBUST_VAL
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


TEST_TEMPLATES = (
    'Bạn biết gì về {title}?',
    'Cho hỏi {title} là gì?',
    'Hãy nói cho tôi biết {title} là gì.',
    'Giới thiệu ngắn gọn về {title} giúp tôi.',
    'Em muốn hỏi về {title}.',
    '{title} là gì thế?',
    'Trình bày ngắn gọn {title} là gì.',
    'Bạn định nghĩa giúp {title} nhé.',
)
VAL_TEMPLATES = (
    'Mình muốn biết {title} là gì.',
    'Bạn có biết {title} không?',
    'Giải thích giúp mình {title}.',
    'Một câu về {title}: đó là gì?',
    '{title} là gì nhỉ?',
    'Hãy cho mình biết về {title}.',
    'Cho mình hỏi về {title}.',
    'Nói ngắn gọn về {title}.',
)
# Fixed questions of earlier rounds that were not kept in a template list.
OLD_QUESTIONS = (
    '{title} là gì?',
    'Giải thích ngắn gọn về {title}.',
    'Nêu định nghĩa của {title}.',
    'Theo đoạn văn, {title} là gì?',
    'Bạn có thể cho biết {title} là gì không?',
    'Cho tôi biết {title} là gì.',
)
TEST_QUOTAS = {'general': 48, 'people': 32, 'places': 16, 'media': 16, 'species': 16}
VAL_QUOTAS = {'general': 36, 'people': 24, 'places': 12, 'media': 12, 'species': 12}
V4ONLY_QUOTAS = {'general': 24, 'people': 16, 'places': 8, 'media': 8, 'species': 8}
KNOWN_TEST = 128
READING_TEST = 120
PUBLIC_PROBES = (
    'Hà Nội là gì?',
    'Máy tính là gì?',
    'Trí tuệ nhân tạo là gì?',
    'Mặt Trời là gì?',
    'Quang hợp là gì?',
    'Nước là gì?',
    'Tiếng Việt là gì?',
    'Nguyên tử là gì?',
    'Xin chào, bạn có thể làm gì?',
    'Vì sao cây cần ánh sáng?',
    'So sánh Mặt Trời và Mặt Trăng.',
    'Hai cộng hai bằng bao nhiêu?',
    'Hãy viết hai câu giới thiệu về Việt Nam.',
    'Thủ đô của Việt Nam là thành phố nào?',
    'Ai là chủ tịch nước hiện nay?',
    'Zqxvurn là gì?',
)
NATURAL_QUESTIONS = (
    'Phở là gì?',
    'Bánh chưng là gì?',
    'Áo dài là gì?',
    'Truyện Kiều là gì?',
    'Ai là tác giả Truyện Kiều?',
    'Nguyễn Du là ai?',
    'Hồ Chí Minh là ai?',
    'Thành phố Hồ Chí Minh là gì?',
    'Sông Mê Kông là gì?',
    'Vịnh Hạ Long là gì?',
    'Đà Lạt là gì?',
    'Sao Hỏa là gì?',
    'Sao Thổ là gì?',
    'Mặt Trăng là gì?',
    'Kim cương là gì?',
    'Lúa là gì?',
    'Cà phê là gì?',
    'Bóng đá là gì?',
    'Thủ đô của Pháp là thành phố nào?',
    'Python là gì?',
    'Vi khuẩn là gì?',
    'Động đất là gì?',
    'Tiếng Anh là gì?',
    'Albert Einstein là ai?',
)
PARENT = Path('outputs/instruction-v4-robust/manifest.json')
BALANCED = Path('outputs/instruction-v4-balanced/manifest.json')
DIVERSE = Path('outputs/instruction-v4-diverse/manifest.json')
ROBUSTNESS = Path('outputs/instruction-v4-results/robustness-cases.json')


def take(pool, quotas, salt, taken):
    """Pick by salted hash order, at most quotas[category] per category and one item per definition group."""
    counts, groups, chosen = Counter(), set(), []
    for item in sorted(pool, key=lambda r: digest(salt + r['article_id'])):
        if (
            item['article_id'] in taken
            or item['group'] in groups
            or counts[item['category']] >= quotas.get(item['category'], 0)
        ):
            continue
        counts[item['category']] += 1
        groups.add(item['group'])
        chosen.append(item)
        taken.add(item['article_id'])
    if counts != Counter({k: v for k, v in quotas.items() if v}):
        raise ValueError(f'Not enough candidates for {salt}: {dict(counts)}')
    return chosen


def jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--v4-ids', type=Path, required=True, help='IDs of the v4-wiki-r3 splits (JSON: {"ids": {split: [...]}})'
    )
    p.add_argument('--reference', type=Path, required=True, help='Reference articles the robust set was built from')
    p.add_argument('--eval-dir', type=Path, default=Path('configs/instruction-eval-w4'))
    p.add_argument('--manifest-dir', type=Path, default=Path('outputs/instruction-wiki-v4'))
    a = p.parse_args()
    for folder in (a.eval_dir, a.manifest_dir):
        if folder.exists():
            raise FileExistsError(folder)
    parent = read_json(PARENT)
    tok = load_text_tokenizer(parent['tokenizer']['file'], expected_sha256=parent['tokenizer']['sha256'])
    special = parent['tokenizer']['special_token_ids']
    context_length = parent['batch_contract']['context_length']
    v4 = {k: set(v) for k, v in read_json(a.v4_ids)['ids'].items()}
    v3 = {
        s: {str(r['id']): r for r in jsonl(f'outputs/v3-expanded/splits/{s}.jsonl')} for s in ('train', 'val', 'test')
    }

    old_templates = set(ROBUST_TRAIN) | set(ROBUST_VAL) | set(ROBUST_TEST) | set(OLD_QUESTIONS)
    old_templates |= set(read_json(DIVERSE)['augmentation']['templates'])
    robustness = read_json(ROBUSTNESS)
    old_templates |= {r['template'] for r in robustness}
    new_templates = set(TEST_TEMPLATES) | set(VAL_TEMPLATES)
    assert len(new_templates) == len(TEST_TEMPLATES) + len(VAL_TEMPLATES) and new_templates.isdisjoint(old_templates)

    # Everything an earlier instruction round trained on or used as a probe.
    robust_train = list(jsonl(parent['split']['files']['train']['file']))
    train_ids = {r['article_id'] for r in robust_train}
    used_ids, used_groups = set(train_ids), {r['group'] for r in robust_train}
    used_titles = {r['title'].casefold() for r in robust_train}
    probe_ids = {r['article_id'] for r in robustness}
    for path in (BALANCED, DIVERSE, PARENT):
        manifest = read_json(path)
        for spec in manifest['evaluation'].values():
            for r in read_json(spec['file']):
                probe_ids.add(r['article_id'])
                probe_ids.update(r.get('context_article_ids', []))
                used_groups.add(r['group'])
                used_titles.add(r['title'].casefold())
        for split in ('val', 'test'):
            for r in jsonl(manifest['split']['files'][split]['file']):
                probe_ids.add(r['article_id'])
                probe_ids.update(r.get('context_article_ids', []))
                used_groups.add(r['group'])
                used_titles.add(r['title'].casefold())
    used_ids |= probe_ids
    robust_prompts = {r['prompt'] for r in robust_train}

    rejects = Counter()

    def candidate(row):
        if str(row['id']) in used_ids:
            rejects['instruction_article'] += 1
            return None
        item = first_definition(row)
        if item is None:
            rejects['quality_rule'] += 1
            return None
        if item['group'] in used_groups or item['title'].casefold() in used_titles or item['title'] in CORE:
            rejects['instruction_definition_or_title'] += 1
            return None
        if not 12 <= len(tok.encode(' ' + item['response']).ids) <= 100:
            rejects['answer_token_budget'] += 1
            return None
        return item

    pretrain_pool = [c for i, r in v3['train'].items() if i in v4['train'] and (c := candidate(r))]
    v4only_ids = v4['train'] - set(v3['train'])
    v4only_pool = [c for r in jsonl(a.reference) if str(r['id']) in v4only_ids and (c := candidate(r))]
    held_out = {**v3['val'], **v3['test']}
    assert held_out.keys().isdisjoint(v4['train'] | set(v3['train']))
    reading_pool = sorted(
        (c for r in held_out.values() if (c := candidate(r))), key=lambda r: digest('w4-reading:' + r['article_id'])
    )

    taken = set()
    test_pretrain = take(pretrain_pool, TEST_QUOTAS, 'w4-test-pretrain:', taken)
    val_pretrain = take(pretrain_pool, VAL_QUOTAS, 'w4-val-pretrain:', taken)
    test_v4only = take(v4only_pool, V4ONLY_QUOTAS, 'w4-test-v4only:', taken)

    def closed(item, template, response):
        r = {k: item[k] for k in ('article_id', 'title', 'url', 'group', 'category')}
        r.update(
            kind='closed_book_definition',
            question_template=template,
            prompt=formatted(template.format(title=item['title'])),
            response=response,
            context_article_ids=[],
            in_v3_train=item['article_id'] in v3['train'],
            in_v4_train=item['article_id'] in v4['train'],
            in_instruction_train=item['article_id'] in train_ids,
        )
        encode_pair(tok, r['prompt'], r['response'], context_length, special)
        return r

    suites = {}
    for name, items, templates in (
        ('test_pretrain', test_pretrain, TEST_TEMPLATES),
        ('val_pretrain', val_pretrain, VAL_TEMPLATES),
        ('test_v4only', test_v4only, TEST_TEMPLATES),
    ):
        suites[name] = [
            closed(item, templates[i % len(templates)], ' ' + item['response']) for i, item in enumerate(items)
        ]

    known_docs = {}
    for r in robust_train:
        if r['kind'] == 'closed_book_definition' and r['article_id'] not in probe_ids and r['title'] not in CORE:
            known_docs.setdefault(r['article_id'], r)
    known = sorted(known_docs.values(), key=lambda r: digest('w4-test-known:' + r['article_id']))[:KNOWN_TEST]
    assert len(known) == KNOWN_TEST
    suites['test_known'] = [
        closed(item, TEST_TEMPLATES[i % len(TEST_TEMPLATES)], item['response']) for i, item in enumerate(known)
    ]

    reading = []
    for i, item in enumerate(reading_pool):
        other = reading_pool[(i + 17) % len(reading_pool)]
        pair = [item['response'], other['response']]
        if int(digest(item['article_id'])[-1], 16) % 2:
            pair.reverse()
        template = TEST_TEMPLATES[len(reading) % len(TEST_TEMPLATES)]
        r = {k: item[k] for k in ('article_id', 'title', 'url', 'group', 'category')}
        r.update(
            kind='reading_definition',
            question_template=template,
            prompt=formatted(template.format(title=item['title']), ' '.join(pair)),
            response=' ' + item['response'],
            context_article_ids=[item['article_id'], other['article_id']],
            in_v3_train=False,
            in_v4_train=False,
            in_instruction_train=False,
        )
        try:
            encode_pair(tok, r['prompt'], r['response'], context_length, special)
        except ValueError:
            rejects['reading_context_budget'] += 1
            continue
        reading.append(r)
        if len(reading) == READING_TEST:
            break
    assert len(reading) == READING_TEST
    suites['test_reading'] = reading
    # Read, never scored; some public probes are robust train prompts on purpose, and the flag says which.
    suites['test_natural'] = [
        {
            'article_id': f'probe-{i:02d}',
            'title': q,
            'kind': 'open_question',
            'source': source,
            'question_template': None,
            'prompt': formatted(q),
            'response': None,
            'context_article_ids': [],
            'prompt_in_robust_train': formatted(q) in robust_prompts,
        }
        for i, (q, source) in enumerate(
            [(q, 'public_probe_v4') for q in PUBLIC_PROBES] + [(q, 'natural_w4') for q in NATURAL_QUESTIONS]
        )
    ]

    # Checks that make the groups mean what their names say.
    ids = {name: {r['article_id'] for r in rows} for name, rows in suites.items()}
    names = [n for n in suites if n != 'test_natural']
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            assert ids[x].isdisjoint(ids[y]), (x, y)
    assert ids['test_known'] <= train_ids and ids['test_known'].isdisjoint(probe_ids)
    for name in ('test_pretrain', 'val_pretrain'):
        assert ids[name] <= (set(v3['train']) & v4['train']) and ids[name].isdisjoint(used_ids)
    assert ids['test_v4only'] <= v4only_ids and ids['test_v4only'].isdisjoint(used_ids)
    contexts = {c for r in reading for c in r['context_article_ids']}
    assert contexts.isdisjoint(v4['train'] | set(v3['train']) | used_ids)
    assert all(r['prompt'] not in robust_prompts for name in names for r in suites[name])

    a.eval_dir.mkdir(parents=True)
    a.manifest_dir.mkdir(parents=True)
    evaluation = {k: v for k, v in parent['evaluation'].items() if k.startswith('val_')}
    for name, rows in suites.items():
        path = a.eval_dir / (name + '.json')
        write_json(path, rows)
        evaluation[name] = {'file': path.as_posix(), 'sha256': file_hash(path), 'examples': len(rows)}
    sources = {
        'v4_ids': {
            'file': a.v4_ids.as_posix(),
            'sha256': file_hash(a.v4_ids),
            'derived_from': 'v4-wiki-r3 splits (train.jsonl SHA-256 7bffbde631bb15e4...)',
        },
        'reference': {'file': a.reference.as_posix(), 'sha256': file_hash(a.reference)},
        'v3_splits': {s: file_hash(f'outputs/v3-expanded/splits/{s}.jsonl') for s in ('train', 'val', 'test')},
        'robust_manifest_sha256': file_hash(PARENT),
    }
    summary = {
        'created': datetime.now(timezone.utc).isoformat(),
        'sources': sources,
        'test_templates': TEST_TEMPLATES,
        'val_templates': VAL_TEMPLATES,
        'quotas': {'test_pretrain': TEST_QUOTAS, 'val_pretrain': VAL_QUOTAS, 'test_v4only': V4ONLY_QUOTAS},
        'counts': {name: len(rows) for name, rows in suites.items()},
        'categories': {name: dict(Counter(r.get('category') for r in rows)) for name, rows in suites.items()},
        'natural_prompts_in_robust_train': [r['title'] for r in suites['test_natural'] if r['prompt_in_robust_train']],
        'known_in_v4_train': sum(r['in_v4_train'] for r in suites['test_known']),
        'known_in_v3_train': sum(r['in_v3_train'] for r in suites['test_known']),
        'pools': {'pretrain': len(pretrain_pool), 'v4only': len(v4only_pool), 'reading': len(reading_pool)},
        'rejects': dict(rejects),
        'checks': {
            'groups_disjoint': True,
            'known_from_instruction_train': True,
            'pretrain_in_v3_and_v4_train_not_instruction': True,
            'v4only_not_in_v3_train': True,
            'reading_targets_and_passages_outside_all_training': True,
            'no_prompt_in_robust_train': True,
            'templates_new': True,
        },
        'policy': 'Test files are not generated against any model before every compared checkpoint is locked; opened once.',
    }
    write_json(a.eval_dir / 'summary.json', summary)
    manifest = deepcopy(parent)
    manifest['version'] = 'wiki-v4-instruction-comparison'
    manifest['parent_manifest_sha256'] = file_hash(PARENT)
    manifest['evaluation'] = evaluation
    manifest['round_design'] = {
        'created': summary['created'],
        'purpose': 'Same robust train data and selection; compare instruction models tuned from gpt-wiki-v4 and from GPT-L v3',
        'train_and_val_unchanged_from': PARENT.as_posix(),
        'evaluation_summary': (a.eval_dir / 'summary.json').as_posix(),
        'evaluation_summary_sha256': file_hash(a.eval_dir / 'summary.json'),
    }
    write_json(a.manifest_dir / 'manifest.json', manifest)
    print(
        json.dumps(
            {
                'counts': summary['counts'],
                'pools': summary['pools'],
                'rejects': summary['rejects'],
                'known_in_v4_train': summary['known_in_v4_train'],
            },
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()
