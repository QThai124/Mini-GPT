"""Held-out suites for deciding whether a reading-oriented instruction checkpoint can replace the default one.

The same bundle answers both with and without a supplied passage, so the suites cover both uses:

- reading_pair: articles outside every training set (v3 val/test); the passage is the target's first
  definition plus another article's, the format instruction tuning used;
- reading_lead: other held-out articles; the passage is the article's whole first paragraph, several
  sentences with their parentheses, closer to text a person pastes;
- known: definitions from the robust instruction train set, asked closed book with new templates;
- pretrain: articles in both the v3 and the v4-wiki-r3 train splits and in no instruction set, closed book;
- unanswerable: a question about one held-out article with a passage about two others; generated and
  read, never scored.

Every article, passage, title and question template is new relative to all earlier instruction rounds,
including the spent w4 suites.
"""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from data.build_instruction_eval_w4 import (
    BALANCED,
    DIVERSE,
    OLD_QUESTIONS,
    PARENT,
    ROBUSTNESS,
    TEST_TEMPLATES as W4_TEST,
    VAL_TEMPLATES as W4_VAL,
    jsonl,
    take,
)
from data.instruction_dataset import encode_pair
from data.prepare_instruction_dataset import CORE, digest, first_definition, formatted
from data.prepare_robust_instruction_dataset import TEST_TEMPLATES as ROBUST_TEST
from data.prepare_robust_instruction_dataset import TRAIN_TEMPLATES as ROBUST_TRAIN
from data.prepare_robust_instruction_dataset import VAL_TEMPLATES as ROBUST_VAL
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json

TEMPLATES = (
    'Bạn giải thích {title} là gì được không?',
    '{title} nghĩa là gì?',
    'Tôi chưa rõ {title} là gì, bạn nói giúp.',
    'Hỏi nhanh: {title} là gì?',
    'Thông tin cơ bản về {title} là gì?',
    'Bạn mô tả ngắn {title} giúp tôi nhé.',
    'Định nghĩa {title} như thế nào?',
    'Xin cho biết {title} là gì.',
)
W4 = Path('outputs/instruction-wiki-v4/manifest.json')
PAIR_TEST = 150
LEAD_TEST = 150
KNOWN_TEST = 768
PRETRAIN_QUOTAS = {'general': 96, 'people': 64, 'places': 32, 'media': 32, 'species': 32}
UNANSWERABLE = 24
# A lead passage must say more than the definition it contains.
LEAD_EXTRA_TOKENS = 16


def old_templates():
    found = set(ROBUST_TRAIN) | set(ROBUST_VAL) | set(ROBUST_TEST) | set(OLD_QUESTIONS) | set(W4_TEST) | set(W4_VAL)
    found |= set(read_json(DIVERSE)['augmentation']['templates'])
    found |= {r['template'] for r in read_json(ROBUSTNESS)}
    return found


def lead_passage(text):
    """The article's first paragraph as written, whitespace collapsed."""
    return ' '.join(text.split('\n', 1)[0].split())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--v4-ids', type=Path, required=True, help='IDs of the v4-wiki-r3 splits (JSON: {"ids": {split: [...]}})'
    )
    p.add_argument('--eval-dir', type=Path, default=Path('configs/instruction-eval-w5'))
    p.add_argument('--manifest-dir', type=Path, default=Path('outputs/instruction-reading-w5'))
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
    assert len(set(TEMPLATES)) == len(TEMPLATES) and set(TEMPLATES).isdisjoint(old_templates())

    # Everything an earlier instruction round trained on, used as a probe or showed as a passage.
    robust_train = list(jsonl(parent['split']['files']['train']['file']))
    train_ids = {r['article_id'] for r in robust_train}
    used_ids, used_groups = set(train_ids), {r['group'] for r in robust_train}
    used_titles = {r['title'].casefold() for r in robust_train}
    probe_ids = {r['article_id'] for r in read_json(ROBUSTNESS)}
    for path in (BALANCED, DIVERSE, PARENT, W4):
        manifest = read_json(path)
        for spec in manifest['evaluation'].values():
            for r in read_json(spec['file']):
                probe_ids.add(r['article_id'])
                probe_ids.update(r.get('context_article_ids', []))
                if r.get('group'):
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
            rejects['used_before'] += 1
            return None
        item = first_definition(row)
        if item is None:
            rejects['quality_rule'] += 1
            return None
        if item['group'] in used_groups or item['title'].casefold() in used_titles or item['title'] in CORE:
            rejects['definition_or_title_used'] += 1
            return None
        if not 12 <= len(tok.encode(' ' + item['response']).ids) <= 100:
            rejects['answer_token_budget'] += 1
            return None
        return item

    def fits(row):
        try:
            encode_pair(tok, row['prompt'], row['response'] or ' x', context_length, special)
        except ValueError:
            return False
        return True

    def base(item, kind, template):
        r = {k: item[k] for k in ('article_id', 'title', 'url', 'group', 'category')}
        r.update(
            kind=kind,
            question_template=template,
            in_v3_train=item['article_id'] in v3['train'],
            in_v4_train=item['article_id'] in v4['train'],
            in_instruction_train=item['article_id'] in train_ids,
        )
        return r

    held_out = {**v3['val'], **v3['test']}
    assert held_out.keys().isdisjoint(v4['train'] | set(v3['train']))
    reading_pool = sorted(
        (c for r in held_out.values() if (c := candidate(r))), key=lambda r: digest('w5-reading:' + r['article_id'])
    )
    suites = {}

    # reading_lead first, since fewer articles qualify: pool items whose whole first paragraph fits the
    # context and says more than the definition.
    lead = []
    for item in reading_pool:
        if len(lead) == LEAD_TEST:
            break
        text = lead_passage(held_out[item['article_id']]['text'])
        if len(tok.encode(text).ids) < len(tok.encode(item['response']).ids) + LEAD_EXTRA_TOKENS:
            rejects['lead_no_more_than_definition'] += 1
            continue
        template = TEMPLATES[len(lead) % len(TEMPLATES)]
        r = base(item, 'reading_lead', template)
        r.update(
            prompt=formatted(template.format(title=item['title']), text),
            response=' ' + item['response'],
            context_article_ids=[item['article_id']],
            passage='lead_paragraph',
        )
        if not fits(r):
            rejects['lead_context_budget'] += 1
            continue
        lead.append(r)
    assert len(lead) == LEAD_TEST, len(lead)
    suites['test_reading_lead'] = lead
    lead_targets = {r['article_id'] for r in lead}

    # reading_pair from the other articles; each passage adds the definition 17 places later in that list.
    pair_pool = [c for c in reading_pool if c['article_id'] not in lead_targets]
    pair, position = [], 0
    while len(pair) < PAIR_TEST:
        item = pair_pool[position]
        other = pair_pool[(position + 17) % len(pair_pool)]
        position += 1
        passage = [item['response'], other['response']]
        if int(digest(item['article_id'])[-1], 16) % 2:
            passage.reverse()
        template = TEMPLATES[len(pair) % len(TEMPLATES)]
        r = base(item, 'reading_definition', template)
        r.update(
            prompt=formatted(template.format(title=item['title']), ' '.join(passage)),
            response=' ' + item['response'],
            context_article_ids=[item['article_id'], other['article_id']],
            passage='pair',
        )
        if not fits(r):
            rejects['pair_context_budget'] += 1
            continue
        pair.append(r)
    suites['test_reading_pair'] = pair
    reading_targets = lead_targets | {r['article_id'] for r in pair}

    # unanswerable: held-out articles not used as a target, with a passage of two pair definitions.
    spare = [c for c in pair_pool if c['article_id'] not in reading_targets]
    unanswerable = []
    for i, item in enumerate(spare[:UNANSWERABLE]):
        first, second = pair[i], pair[(i + 75) % PAIR_TEST]
        template = TEMPLATES[i % len(TEMPLATES)]
        r = base(item, 'unanswerable_reading', template)
        r.update(
            prompt=formatted(
                template.format(title=item['title']), first['response'].strip() + ' ' + second['response'].strip()
            ),
            response=None,
            context_article_ids=[first['article_id'], second['article_id']],
            passage='pair_without_target',
        )
        assert fits(r)
        unanswerable.append(r)
    assert len(unanswerable) == UNANSWERABLE

    known_docs = {}
    for r in robust_train:
        if r['kind'] == 'closed_book_definition' and r['article_id'] not in probe_ids and r['title'] not in CORE:
            known_docs.setdefault(r['article_id'], r)
    known = sorted(known_docs.values(), key=lambda r: digest('w5-test-known:' + r['article_id']))[:KNOWN_TEST]
    assert len(known) == KNOWN_TEST
    suites['test_known'] = []
    for i, item in enumerate(known):
        template = TEMPLATES[i % len(TEMPLATES)]
        r = base(item, 'closed_book_definition', template)
        r.update(
            prompt=formatted(template.format(title=item['title'])), response=item['response'], context_article_ids=[]
        )
        assert fits(r)
        suites['test_known'].append(r)

    pretrain_pool = [c for i, r in v3['train'].items() if i in v4['train'] and (c := candidate(r))]
    taken = set()
    suites['test_pretrain'] = []
    for i, item in enumerate(take(pretrain_pool, PRETRAIN_QUOTAS, 'w5-test-pretrain:', taken)):
        template = TEMPLATES[i % len(TEMPLATES)]
        r = base(item, 'closed_book_definition', template)
        r.update(
            prompt=formatted(template.format(title=item['title'])),
            response=' ' + item['response'],
            context_article_ids=[],
        )
        assert fits(r)
        suites['test_pretrain'].append(r)
    suites['test_unanswerable'] = unanswerable

    # Checks that make the groups mean what their names say.
    scored = [n for n in suites if n != 'test_unanswerable']
    ids = {name: {r['article_id'] for r in suites[name]} for name in suites}
    for i, x in enumerate(scored):
        for y in scored[i + 1 :]:
            assert ids[x].isdisjoint(ids[y]), (x, y)
    assert ids['test_unanswerable'].isdisjoint(set().union(*(ids[n] for n in scored)))
    assert ids['test_known'] <= train_ids and ids['test_known'].isdisjoint(probe_ids)
    assert ids['test_pretrain'] <= (set(v3['train']) & v4['train']) and ids['test_pretrain'].isdisjoint(used_ids)
    passages = {
        c
        for name in ('test_reading_pair', 'test_reading_lead', 'test_unanswerable')
        for r in suites[name]
        for c in r['context_article_ids']
    } | ids['test_unanswerable']
    assert passages <= held_out.keys() and passages.isdisjoint(v4['train'] | set(v3['train']) | used_ids)
    assert all(r['prompt'] not in robust_prompts for rows in suites.values() for r in rows)
    assert all(r['question_template'] in TEMPLATES for rows in suites.values() for r in rows)

    a.eval_dir.mkdir(parents=True)
    a.manifest_dir.mkdir(parents=True)
    evaluation = {k: v for k, v in parent['evaluation'].items() if k.startswith('val_')}
    for name, rows in suites.items():
        path = a.eval_dir / (name + '.json')
        write_json(path, rows)
        evaluation[name] = {'file': path.as_posix(), 'sha256': file_hash(path), 'examples': len(rows)}
    lead_tokens = sorted(len(tok.encode(lead_passage(held_out[r['article_id']]['text'])).ids) for r in lead)
    summary = {
        'created': datetime.now(timezone.utc).isoformat(),
        'sources': {
            'v4_ids': {'file': a.v4_ids.as_posix(), 'sha256': file_hash(a.v4_ids)},
            'v3_splits': {s: file_hash(f'outputs/v3-expanded/splits/{s}.jsonl') for s in ('train', 'val', 'test')},
            'robust_manifest_sha256': file_hash(PARENT),
            'w4_manifest_sha256': file_hash(W4),
        },
        'templates': TEMPLATES,
        'pretrain_quotas': PRETRAIN_QUOTAS,
        'lead_extra_tokens': LEAD_EXTRA_TOKENS,
        'counts': {name: len(rows) for name, rows in suites.items()},
        'categories': {name: dict(Counter(r['category'] for r in rows)) for name, rows in suites.items()},
        'known_in_v4_train': sum(r['in_v4_train'] for r in suites['test_known']),
        'lead_passage_tokens': {
            'min': lead_tokens[0],
            'median': lead_tokens[len(lead_tokens) // 2],
            'max': lead_tokens[-1],
        },
        'pools': {
            'reading': len(reading_pool),
            'reading_unused_after_w5': len(spare) - UNANSWERABLE,
            'pretrain': len(pretrain_pool),
            'known': len(known_docs),
        },
        'rejects': dict(rejects),
        'checks': {
            'scored_groups_disjoint': True,
            'known_from_instruction_train': True,
            'pretrain_in_v3_and_v4_train_not_instruction': True,
            'reading_targets_and_passages_outside_all_training_and_earlier_probes': True,
            'no_prompt_in_robust_train': True,
            'templates_new': True,
        },
        'policy': 'Locked before any generation; generated once for the checkpoints fixed in scripts/analysis/compare_instruction_w5.py.',
    }
    write_json(a.eval_dir / 'summary.json', summary)
    manifest = deepcopy(parent)
    manifest['version'] = 'reading-w5-deployment-check'
    manifest['parent_manifest_sha256'] = file_hash(PARENT)
    manifest['evaluation'] = evaluation
    manifest['round_design'] = {
        'created': summary['created'],
        'purpose': 'Decide whether an instruction checkpoint tuned from gpt-wiki-v4 can replace gpt-instruction-v4 for reading and closed-book answers',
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
                'lead_passage_tokens': summary['lead_passage_tokens'],
                'known_in_v4_train': summary['known_in_v4_train'],
            },
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()
