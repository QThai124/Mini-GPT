"""Entity-disjoint evidence practice; retain D evaluation and audit noisy train labels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import item, MISSING
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


# These pools are disjoint, including individual given names. Natural review2
# names are intentionally absent; no exact review2 question is training data.
GIVEN = {
    'train': 'Ánh Bắc Châu Cường Diễm Đông Đức Duyên Hải Hiền Hiếu Hoài Huy Khánh Lâm Liên Loan Lộc Minh Ngân Ngọc Nhân Oanh Phong Phương Quỳnh Tâm Thắng Thảo Thịnh Tiến Trâm Trí Trúc Tùng Tuyết Uyên Việt Xuân'.split(),
    'val': 'Bách Cảnh Chinh Dân Đạt Đoan Hiệp Hồng Huệ Khoa Lệ Lý Nhung Tấn Thủy'.split(),
    'test': 'Bằng Cầm Diệp Duy Hào Hân Hòa Hưng Hương Lành Luân Nghi Nhuận Quyên Thi'.split(),
}
FAMILY = 'Nguyễn Trần Lê Phạm Hoàng Đỗ Bùi Vũ Phan Hồ'.split()
MIDDLE = 'Văn Thị Minh Ngọc Thanh Hải Xuân Quốc'.split()
VALUES = {
    'city': ['Huế', 'Vinh', 'Cần Thơ', 'Đà Lạt', 'Nha Trang', 'Hải Phòng', 'Hà Nội', 'Đà Nẵng'],
    'job': ['giáo viên', 'bác sĩ', 'đầu bếp', 'thợ may', 'kỹ sư', 'họa sĩ', 'nông dân', 'lập trình viên'],
    'color': ['đỏ', 'xanh', 'vàng', 'tím', 'trắng', 'đen', 'cam', 'hồng'],
    'activity': ['mượn sách', 'trả sách', 'mua bút', 'vẽ tranh', 'tặng hoa', 'trồng cây', 'chơi cờ', 'đọc báo'],
}
LABELS = dict(city='nơi ở', job='nghề nghiệp', color='màu yêu thích', activity='hoạt động')
VERBS = dict(city='sống ở', job='làm', color='thích màu', activity='đã')
QUESTIONS = {
    'city': ['{n} sống tại thành phố nào?', 'Hãy tìm nơi ở của {n}.', 'Người tên {n} ở đâu?', 'Địa điểm sinh sống của {n} là gì?', 'Nơi cư trú của {n} được ghi là đâu?', 'Đoạn văn cho biết {n} sống ở nơi nào?'],
    'job': ['{n} làm nghề nào?', 'Nêu công việc của {n}.', 'Nghề của người tên {n} là gì?', '{n} có nghề nghiệp gì?', 'Công việc được ghi cho {n} là gì?', 'Người mang tên {n} làm nghề gì theo đoạn?'],
    'color': ['{n} thích màu nào?', 'Nêu màu mà {n} yêu thích.', 'Sở thích màu sắc của {n} là gì?', 'Màu nào được {n} ưa thích?', 'Màu ưa thích được ghi cho {n} là gì?', 'Đoạn văn nói {n} yêu thích màu nào?'],
    'activity': ['{n} đã làm gì?', 'Nêu hoạt động của {n}.', 'Người tên {n} thực hiện việc gì?', '{n} đã thực hiện hoạt động nào?', 'Hoạt động được ghi cho {n} là gì?', 'Đoạn văn kể {n} đã làm việc gì?'],
}


def people(split, rng, count):
    """A pool split also keeps full names disjoint; variants share the same pool."""
    chosen = rng.sample(GIVEN[split], count)
    return [n if rng.random() < .45 else f'{rng.choice(FAMILY)} {rng.choice(MIDDLE)} {n}' for n in chosen]


def evidence_rows(split, count):
    rng = random.Random(12101 + ['train', 'val', 'test'].index(split))
    seen = set()
    for index in range(count):
        names = people(split, rng, rng.randint(2, 5))
        absent_name = next(n for n in GIVEN[split] if all(n != name.split()[-1] for name in names))
        attribute = rng.choice(list(VALUES))
        values = rng.sample(VALUES[attribute], len(names))
        facts = dict(zip(names, values))
        target = rng.choice(names)
        # Every supported record has only one selected attribute. Missing queries
        # select either an absent person or a different attribute, never a cue.
        style = rng.randrange(4)
        statements = []
        for name, value in facts.items():
            forms = [f'{name} {VERBS[attribute]} {value}.',
                     f'{name}: {LABELS[attribute]} là {value}.',
                     f'Tên: {name}; {LABELS[attribute]}: {value}.',
                     f'{LABELS[attribute].capitalize()} của {name} là {value}.']
            statements.append(forms[style])
        rng.shuffle(statements)
        context = ' '.join(statements)
        group = 'entity-disjoint:' + hashlib.sha256(json.dumps([split, attribute, facts], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if group in seen:
            continue
        seen.add(group)
        qi = rng.randrange(4) if split == 'train' else 4 if split == 'val' else 5
        suffix = rng.choice(['', ' Chỉ trả lời thông tin được hỏi.', ' Trả lời ngắn gọn theo đoạn văn.'])
        base = dict(source='project_entity_disjoint_evidence', facts=facts, attribute=attribute, entity_pool=split, style=style)
        question = QUESTIONS[attribute][qi].format(n=target)
        yield item(group, 'reading', question + suffix, facts[target], context,
                   **base, query=dict(entity=target, attribute=attribute, inverse=False))
        inverse = [f'Ai {VERBS[attribute]} {facts[target]}?',
                   f'Tìm tên người {VERBS[attribute]} {facts[target]}.',
                   f'Người nào {VERBS[attribute]} {facts[target]}?',
                   f'Hãy cho biết tên người {VERBS[attribute]} {facts[target]}.',
                   f'Tên của người {VERBS[attribute]} {facts[target]} là gì?',
                   f'Theo thông tin trên, người {VERBS[attribute]} {facts[target]} tên gì?'][qi]
        yield item(group, 'reading', inverse + suffix, target, context,
                   **base, query=dict(entity=target, attribute=attribute, inverse=True))
        missing_key = rng.choice([key for key in VALUES if key != attribute])
        missing_name = target
        if rng.random() < .5:
            missing_name, missing_key = absent_name, attribute
        missing_q = QUESTIONS[missing_key][qi].format(n=missing_name)
        yield item(group, 'missing', missing_q + suffix, MISSING, context,
                   **base, query=dict(entity=missing_name, attribute=missing_key, inverse=False))
        # Paired quotation copying teaches the actual input spelling, including
        # multi-token names, rather than selecting a memorized name class.
        copy_q = [f'Chép chính xác nội dung sau: "{target}".',
                  f'Chỉ viết lại chuỗi trong ngoặc kép: "{target}".',
                  f'Lặp nguyên văn tên sau, giữ đúng chữ: "{target}".',
                  f'Trả lời bằng chính xác phần được trích: "{target}".',
                  f'Hãy sao chép nguyên văn tên được trích dẫn: "{target}".',
                  f'Viết đúng phần được đặt giữa hai dấu ngoặc kép: "{target}".'][qi]
        yield item(group, 'copy', copy_q, target, source='project_entity_disjoint_copy', entity_pool=split)


def remove_conflicting_training_prompts(rows):
    """Conservative: quarantine all ambiguous train prompts, not a guessed label.

    Ignore only whitespace, case and terminal sentence punctuation when deciding
    ambiguity. Preserve signed numbers, internal punctuation and original labels.
    Evaluation labels remain untouched and retain multiple valid references.
    """
    by_prompt = defaultdict(list)
    for row in rows:
        by_prompt[row['prompt']].append(row)
    rejected = {}
    for prompt, group in by_prompt.items():
        answers = {r['response'].strip() if r['kind'] in ('copy', 'arithmetic', 'arithmetic_word') else
                   re.sub(r'\s+', ' ', r['response'].strip()).casefold().rstrip('.!?') for r in group}
        if len(answers) > 1:
            rejected[prompt] = dict(answers=sorted({r['response'].strip() for r in group}), ids=[r['id'] for r in group])
    return [r for r in rows if r['prompt'] not in rejected], rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5e'))
    parser.add_argument('--train-groups', type=int, default=16000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    parent_path = Path('outputs/quality-v5d2/manifest.json')
    parent = read_json(parent_path)
    spec = parent['tokenizer']
    tokenizer = load_text_tokenizer(spec['file'], expected_sha256=spec['sha256'])
    inventory, evaluations, quarantine = {}, {}, {}
    for split in ('train', 'val', 'test'):
        source = parent['split']['files'][split]
        assert file_hash(source['file']) == source['sha256']
        rows = [json.loads(line) for line in Path(source['file']).read_text(encoding='utf-8').splitlines()]
        if split == 'train':
            rows, quarantine = remove_conflicting_training_prompts(rows)
        new = list(evidence_rows(split, args.train_groups if split == 'train' else 128))
        rows += new
        accepted, targets = [], 0
        for i, row in enumerate(rows):
            row = dict(row, response=' ' + row['response'].lstrip())
            encoded = encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            targets += int((encoded['targets'] != -100).sum())
            accepted.append(dict(row, id=f'{split}:{i}', tokens=len(encoded['input_ids'])))
        random.Random(12201).shuffle(accepted)
        path = args.output / (split + '.jsonl')
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for row in accepted:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        inventory[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(accepted), expected_targets_with_eos=targets,
                                kinds=dict(Counter(r['kind'] for r in accepted)))
        if split != 'train':
            old_spec = parent['evaluation'][split]
            assert file_hash(old_spec['file']) == old_spec['sha256']
            old = read_json(old_spec['file'])
            # Preserve D IDs, prompts and responses for paired regression review.
            fresh = [dict(r, id=f'{split}:entity:{i}') for i, r in enumerate(new)]
            chosen = old + fresh
            path = args.output / f'evaluation-{split}.json'
            write_json(path, chosen)
            evaluations[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(chosen))
    write_json(args.output / 'training-quarantine.json', quarantine)
    design = {**parent['design'], 'revision_reason': 'Unfamiliar-name substitutions and ambiguous translated labels observed on development; train entity copying and evidence binding.',
              'entity_split': 'New given-name pools and therefore full names are disjoint. Existing D replay is retained and has its original split semantics.',
              'evaluation_sampling': 'Exact complete D evaluation plus128 new entity groups with4 queries each. Report new entity source separately; no final test model inference before lock.',
              'limitations': parent['design']['limitations'] + ['Entity tasks are synthetic and use shared attributes/templates; disjoint names do not prove general language understanding.', 'Natural review2 has now informed design and remains development, not independent final test.']}
    write_json(args.output / 'manifest.json', {**parent, 'version': 'v5e-entity-disjoint-evidence', 'split': {'files': inventory},
              'evaluation': evaluations, 'design': design, 'parent_manifest_sha256': file_hash(parent_path),
              'training_quarantine': dict(file=(args.output/'training-quarantine.json').as_posix(), prompts=len(quarantine), examples=sum(len(r['ids']) for r in quarantine.values()))})
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
