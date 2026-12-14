"""A new v4 round after the first held-out question format failed."""

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from data.instruction_dataset import encode_pair
from data.prepare_instruction_dataset import CORE, digest, formatted
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


TRAIN_TEMPLATES = (
    '{title} là gì?',
    'Giải thích ngắn gọn về {title}.',
    'Hãy định nghĩa {title}.',
    'Tôi muốn tìm hiểu về {title}.',
    'Khái niệm {title} có nghĩa là gì?',
    'Viết một câu giới thiệu về {title}.',
    'Hãy mô tả {title} bằng một câu.',
    'Giải đáp giúp tôi: {title} là gì?',
    'Mình cần một lời giải thích ngắn về {title}.',
    'Bạn hãy giới thiệu khái niệm {title}.',
    'Cho tôi biết {title} là gì.',
    'Bạn có thể cho biết {title} là gì không?',
    '{title} được hiểu là gì?',
    'Tóm tắt ý nghĩa của {title}.',
    'Cho mình một định nghĩa về {title}.',
    '{title}: giải thích ngắn gọn.',
)
VAL_TEMPLATES = (
    'Bạn giải nghĩa {title} cho tôi nhé.',
    'Xin hãy nói ngắn gọn {title} là gì.',
    'Tôi chưa hiểu {title}; hãy giải thích.',
    'Nêu định nghĩa của {title}.',
    'Mô tả ngắn về khái niệm {title}.',
    '{title} có ý nghĩa gì?',
    'Tôi cần biết về {title}.',
    'Giúp tôi hiểu {title}.',
)
TEST_TEMPLATES = (
    'Tôi muốn biết khái niệm {title}.',
    'Hãy cho biết ý nghĩa của {title}.',
    '{title} nghĩa là thế nào?',
    'Bạn hãy giải thích về {title}.',
    'Xin cung cấp định nghĩa ngắn của {title}.',
    'Nói một cách ngắn gọn, {title} là gì?',
    'Mình đang tìm hiểu {title}, bạn giải thích được không?',
    'Định nghĩa nào mô tả {title}?',
)


def main():
    output = Path('outputs/instruction-v4-robust')
    if output.exists():
        raise FileExistsError(output)
    parent_path = Path('outputs/instruction-v4-balanced/manifest.json')
    parent = read_json(parent_path)
    tok = load_text_tokenizer(parent['tokenizer']['file'], expected_sha256=parent['tokenizer']['sha256'])
    special = parent['tokenizer']['special_token_ids']
    original = [
        json.loads(line)
        for line in Path(parent['split']['files']['train']['file']).read_text(encoding='utf-8').splitlines()
    ]
    docs = {r['article_id']: r for r in original if r['kind'] == 'closed_book_definition'}
    reading = [r for r in original if r['kind'] == 'reading_definition']
    train = []
    targets = 0
    rejected = 0

    def rewrite(row, template):
        context = (
            row['prompt'].split('\nCâu hỏi:', 1)[0].removeprefix('Đoạn văn: ')
            if row['kind'] == 'reading_definition'
            else None
        )
        changed = deepcopy(row)
        changed['prompt'] = formatted(template.format(title=row['title']), context)
        changed['question_template'] = template
        pair = encode_pair(tok, changed['prompt'], changed['response'], 256, special)
        return changed, int((pair['targets'] != -100).sum())

    for row in docs.values():
        for template in TRAIN_TEMPLATES:
            changed, count = rewrite(row, template)
            train.append(changed)
            targets += count
    for row in reading:
        pool = sorted(TRAIN_TEMPLATES, key=lambda t: digest('robust-reading:' + row['article_id'] + t))
        accepted = 0
        for template in pool:
            try:
                changed, count = rewrite(row, template)
            except ValueError:
                rejected += 1
                continue
            train.append(changed)
            targets += count
            accepted += 1
            if accepted == 4:
                break
        assert accepted > 0
    train_prompts = {r['prompt'] for r in train}
    assert len(train_prompts) == len(train)

    old_known = {
        r['article_id'] for name in ('val_known', 'test_known') for r in read_json(parent['evaluation'][name]['file'])
    }
    old_known.update(r['article_id'] for r in read_json('outputs/instruction-v4-results/robustness-cases.json'))
    available = sorted(
        (r for key, r in docs.items() if key not in old_known and r['title'] not in CORE),
        key=lambda r: digest('robust-v4-new-known:' + r['article_id']),
    )
    evaluations = {}
    for split, count, templates, offset in [('val', 96, VAL_TEMPLATES, 0), ('test', 128, TEST_TEMPLATES, 96)]:
        cases = [
            rewrite(row, templates[i % len(templates)])[0] for i, row in enumerate(available[offset : offset + count])
        ]
        assert len(cases) == count
        evaluations[split + '_known'] = cases
        old_cases = read_json(parent['evaluation'][split + '_reading']['file'])
        old_ids = {article for row in old_cases for article in row['context_article_ids']}
        pool = [
            json.loads(line)
            for line in Path(parent['split']['files'][split]['file']).read_text(encoding='utf-8').splitlines()
        ]
        pool = sorted(
            (r for r in pool if r['kind'] == 'reading_definition' and old_ids.isdisjoint(r['context_article_ids'])),
            key=lambda r: digest('robust-v4-new-reading:' + r['article_id']),
        )
        cases = []
        for row in pool:
            try:
                changed, _ = rewrite(row, templates[len(cases) % len(templates)])
            except ValueError:
                continue
            cases.append(changed)
            if len(cases) == count:
                break
        assert len(cases) == count, (split, len(cases))
        evaluations[split + '_reading'] = cases
    new_known_ids = [{r['article_id'] for r in evaluations[split + '_known']} for split in ('val', 'test')]
    assert new_known_ids[0].isdisjoint(new_known_ids[1])
    assert all(old_known.isdisjoint(ids) for ids in new_known_ids)
    assert all(r['prompt'] not in train_prompts for cases in evaluations.values() for r in cases)
    assert set(TRAIN_TEMPLATES).isdisjoint(VAL_TEMPLATES) and set(TRAIN_TEMPLATES).isdisjoint(TEST_TEMPLATES)
    assert set(VAL_TEMPLATES).isdisjoint(TEST_TEMPLATES)

    output.mkdir(parents=True)
    path = output / 'train.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for row in train:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    manifest = deepcopy(parent)
    manifest['version'] = 'v4-robust-question-instruction'
    manifest['parent_manifest_sha256'] = file_hash(parent_path)
    manifest['split']['files']['train'] = {
        'file': path.as_posix(),
        'sha256': file_hash(path),
        'examples': len(train),
        'articles': len(docs),
        'expected_targets_with_eos': targets,
        'kinds': dict(Counter(r['kind'] for r in train)),
    }
    manifest['evaluation'] = {}
    for name, cases in evaluations.items():
        path = output / 'evaluation' / (name + '.json')
        write_json(path, cases)
        manifest['evaluation'][name] = {'file': path.as_posix(), 'sha256': file_hash(path), 'examples': len(cases)}
    manifest['round_design'] = {
        'created': datetime.now(timezone.utc).isoformat(),
        'reason': 'Previous v4 test exposed question-prefix copying; previous test is now legacy development/regression only',
        'train_templates': TRAIN_TEMPLATES,
        'val_templates': VAL_TEMPLATES,
        'test_templates': TEST_TEMPLATES,
        'fresh_known_fact_ids': True,
        'fresh_reading_context_ids_relative_to_previous_generation_suites': True,
        'reading_train_variants_per_article': 4,
        'rejected_overlength_reading_variants': rejected,
        'old_validation_and_test_phrases_in_training': True,
        'new_test_not_generated_before_lock': True,
        'scope': 'Known facts remain training facts; only IDs of evaluation probes and question templates are fresh.',
    }
    write_json(output / 'manifest.json', manifest)
    write_json(
        output / 'preflight-audit.json',
        {
            'status': 'verified',
            'training_examples': len(train),
            'targets': targets,
            'train_eval_prompt_overlap': 0,
            'known_val_test_id_overlap': 0,
            'old_known_ids_excluded': len(old_known),
            'new_known_ids': [len(ids) for ids in new_known_ids],
            'evaluation_counts': {name: len(cases) for name, cases in evaluations.items()},
            'every_pair_fits_context_without_truncation': True,
            'old_data_unchanged': True,
        },
    )
    print(json.dumps(manifest['split']['files']['train'], indent=2))


if __name__ == '__main__':
    main()
