"""Diversify training questions only; preserve every held-out article and case."""
from copy import deepcopy
import json
from pathlib import Path

from data.instruction_dataset import encode_pair
from data.prepare_instruction_dataset import digest, formatted
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


TEMPLATES = (
    'Hãy định nghĩa {title}.',
    'Tôi muốn tìm hiểu về {title}.',
    'Khái niệm {title} có nghĩa là gì?',
    'Viết một câu giới thiệu về {title}.',
    'Hãy mô tả {title} bằng một câu.',
    'Giải đáp giúp tôi: {title} là gì?',
    'Mình cần một lời giải thích ngắn về {title}.',
    'Bạn hãy giới thiệu khái niệm {title}.',
)


def main():
    parent = Path('outputs/instruction-v4-balanced/manifest.json')
    manifest = read_json(parent); output = Path('outputs/instruction-v4-diverse')
    if output.exists():raise FileExistsError(output)
    tokenizer = load_text_tokenizer(manifest['tokenizer']['file'], expected_sha256=manifest['tokenizer']['sha256'])
    special = manifest['tokenizer']['special_token_ids']
    original = [json.loads(line) for line in Path(manifest['split']['files']['train']['file']).open(encoding='utf-8')]
    original_prompts = {r['prompt'] for r in original}
    docs = {r['article_id']: r for r in original if r['kind'] == 'closed_book_definition'}
    augmented = list(original)
    for article_id, record in docs.items():
        pool = sorted(TEMPLATES, key=lambda t: digest('question-diversity:' + article_id + ':' + t))
        for template in pool[:2]:
            row = deepcopy(record)
            row['prompt'] = formatted(template.format(title=row['title']))
            assert row['prompt'] not in original_prompts
            encode_pair(tokenizer, row['prompt'], row['response'], 256, special)
            row['augmentation'] = 'additional training paraphrase, reference answer unchanged'
            augmented.append(row)
    output.mkdir(parents=True)
    path = output / 'train.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in augmented:f.write(json.dumps(row, ensure_ascii=False) + '\n')
    targets = sum(int((encode_pair(tokenizer, r['prompt'], r['response'], 256, special)['targets'] != -100).sum()) for r in augmented)
    train_prompts = {r['prompt'] for r in augmented}
    for name, spec in manifest['evaluation'].items():
        assert file_hash(spec['file']) == spec['sha256']
        assert all(r['prompt'] not in train_prompts for r in read_json(spec['file']))
    manifest['version'] = 'v4-diverse-definition-instruction'
    manifest['parent_manifest_sha256'] = file_hash(parent)
    manifest['split']['files']['train'] = {'file': path.as_posix(), 'sha256': file_hash(path),
        'examples': len(augmented), 'articles': len(docs), 'expected_targets_with_eos': targets,
        'kinds': {'closed_book_definition': len(docs) * 4, 'reading_definition': len(original) - len(docs) * 2}}
    manifest['augmentation'] = {'reason': 'Validation outputs copied unseen question prefixes into their answers',
        'templates': list(TEMPLATES), 'additional_questions_per_article': 2,
        'validation_and_test_records_unchanged': True, 'test_not_generated_before_amendment': True}
    write_json(output / 'manifest.json', manifest)
    print(json.dumps(manifest['split']['files']['train'], indent=2))


if __name__ == '__main__':main()
