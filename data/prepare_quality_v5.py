"""Deterministic multitask data; independent article/entity/problem groups per split."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from data.instruction_dataset import encode_pair
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json

MISSING = 'Đoạn văn không cung cấp thông tin này.'


def bucket(key):
    value = int(hashlib.sha256(key.encode('utf-8')).hexdigest()[:8], 16) % 10
    return 'train' if value < 8 else 'val' if value == 8 else 'test'


def prompt(question, context=None):
    return (f'Đoạn văn: {context}\n' if context else '') + f'Câu hỏi: {question}\nTrả lời:'


def item(group, kind, question, response, context=None, **extra):
    return dict(group=group, kind=kind, prompt=prompt(question, context), response=response, **extra)


def reading_rows(split, count):
    rng = random.Random({'train': 7101, 'val': 7102, 'test': 7103}[split])
    family = 'Nguyễn Trần Lê Phạm Hoàng Đỗ Bùi Vũ Phan Hồ'.split()
    middle = 'Văn Thị Minh Ngọc Thanh Hải Xuân Quốc'.split()
    given = 'An Bình Chi Dũng Giang Hà Hạnh Hùng Khang Lan Linh Long Mai Nam Nga Nhi Phúc Quân Sơn Trang Tuấn Vân Vy Yến'.split()
    names = [f'{a} {b} {c}' for a in family for b in middle for c in given
             if bucket(f'person:{a} {b} {c}') == split]
    cities = ['Hà Nội', 'Đà Nẵng', 'Huế', 'Hải Phòng', 'Cần Thơ', 'Đà Lạt', 'Nha Trang', 'Vinh']
    colors = ['đỏ', 'xanh', 'vàng', 'tím', 'trắng', 'đen', 'cam', 'hồng']
    jobs = ['giáo viên', 'kỹ sư', 'bác sĩ', 'họa sĩ', 'đầu bếp', 'thợ may', 'nông dân', 'lập trình viên']
    questions = {
        'city': ['{n} sống ở đâu?', '{n} đang sống tại thành phố nào?', 'Cho biết nơi ở của {n}.', 'Nơi sinh sống của {n} là đâu?'],
        'color': ['{n} thích màu gì?', 'Màu yêu thích của {n} là gì?', 'Cho biết màu mà {n} yêu thích.', '{n} yêu thích màu nào?'],
        'job': ['{n} làm nghề gì?', 'Nghề nghiệp của {n} là gì?', 'Cho biết công việc của {n}.', 'Công việc của {n} là nghề nào?'],
        'age': ['{n} bao nhiêu tuổi?', 'Tuổi của {n} là bao nhiêu?', 'Cho biết số tuổi của {n}.', '{n} hiện mấy tuổi?'],
    }
    for index in range(count):
        people = rng.sample(names, rng.randint(2, 4))
        target = rng.randrange(len(people))
        attribute = rng.choice(list(questions))
        facts = []
        values = []
        for n in people:
            value = dict(city=rng.choice(cities), color=rng.choice(colors), job=rng.choice(jobs), age=str(rng.randint(18, 70)))
            values.append(value)
            # All four attributes are explicit; a negative case asks for an absent attribute.
            style = rng.randrange(3)
            if style == 0:
                facts.append(f'{n} {value["age"]} tuổi, sống ở {value["city"]}, làm {value["job"]} và thích màu {value["color"]}.')
            elif style == 1:
                facts.append(f'{n} là {value["job"]} tại {value["city"]}. Người này {value["age"]} tuổi và yêu thích màu {value["color"]}.')
            else:
                facts.append(f'Tên: {n}; tuổi: {value["age"]}; nơi ở: {value["city"]}; nghề nghiệp: {value["job"]}; màu yêu thích: {value["color"]}.')
        context = ' '.join(facts)
        qi = rng.randrange(2) if split == 'train' else 2 if split == 'val' else 3
        question = questions[attribute][qi].format(n=people[target]) + ' Chỉ trả lời thông tin được hỏi.'
        group = f'reading:{split}:{index}'
        yield item(group, 'reading', question, values[target][attribute], context,
                   entities=people, target_position=target, attribute=attribute, source='project_synthetic')
        if index % 2:
            missing_name = rng.choice([n for n in names if n not in people])
            absent_q = questions[attribute][qi].format(n=missing_name)
            negative = dict(negative_type='absent_entity', queried_entity=missing_name, attribute=attribute)
        else:
            absent_field = rng.choice(['Ngày sinh', 'Số điện thoại', 'Địa chỉ email', 'Món ăn yêu thích'])
            absent_q = absent_field + f' của {people[target]} là gì?'
            negative = dict(negative_type='absent_attribute', queried_entity=people[target], attribute=absent_field)
        yield item(group, 'missing', absent_q, MISSING, context, entities=people, source='project_synthetic', **negative)


def arithmetic_rows(split):
    forms = {
        'train': ['{a} {op} {b} bằng bao nhiêu?', 'Tính {a} {op} {b}. Chỉ trả lời kết quả.', 'Kết quả của {a} {op} {b} là gì?', '{a} {symbol} {b} = ?'],
        'val': ['Cho biết giá trị của phép tính {a} {op} {b}.'],
        'test': ['Hãy tính giúp tôi: {a} {symbol} {b}.'],
    }
    for op, symbol in [('cộng', '+'), ('trừ', '-'), ('nhân', '×')]:
        limit = 51 if op != 'nhân' else 13
        for a in range(limit):
            for b in range(limit):
                # Commutative reversals cannot cross split boundaries.
                group = f'math:{op}:{min(a,b)}:{max(a,b)}' if op != 'trừ' else f'math:{op}:{a}:{b}'
                if bucket(group) != split:
                    continue
                result = a+b if op == 'cộng' else a-b if op == 'trừ' else a*b
                for form in forms[split]:
                    yield item(group, 'arithmetic', form.format(a=a, b=b, op=op, symbol=symbol), str(result),
                               operands=[a, b], operation=op, source='project_verified_arithmetic')


def format_rows(split, count):
    rng = random.Random({'train': 7201, 'val': 7202, 'test': 7203}[split])
    words = ['hoa', 'lá', 'mây', 'mưa', 'nắng', 'biển', 'núi', 'sông', 'sách', 'bút', 'bàn', 'ghế', 'cam', 'táo', 'xoài', 'ổi', 'chó', 'mèo', 'chim', 'cá']
    emitted = 0
    while emitted < count:
        selected = rng.sample(words, rng.randint(3, 6))
        group = 'list:' + '|'.join(selected)
        if bucket(group) != split:
            continue
        index = rng.randrange(len(selected))
        sequence = ', '.join(selected)
        if split == 'train':
            question = rng.choice([f'Trong danh sách {sequence}, từ thứ {index+1} là gì?',
                                   f'Chọn phần tử thứ {index+1} trong danh sách: {sequence}.'])
        elif split == 'val':
            question = f'Hãy lấy mục ở vị trí {index+1} của danh sách: {sequence}.'
        else:
            question = f'Danh sách gồm: {sequence}. Trả lời bằng từ ở vị trí thứ {index+1}.'
        yield item(group, 'format', question, selected[index], source='project_verified_list_selection')
        emitted += 1


def curated_rows(split, path):
    for entry in read_json(path):
        for q in entry[split]:
            yield item('curated:' + entry['id'], 'conversation', q, entry['response'], source='project_handwritten',
                       evaluation_scope='known intent, held-out wording; not unseen-intent generalization')


def xquad_rows(raw, split):
    articles = sorted(read_json(raw)['data'], key=lambda a: hashlib.sha256(a['title'].encode()).hexdigest())
    chosen = articles[:32] if split == 'train' else articles[32:40] if split == 'val' else articles[40:]
    for article in chosen:
        for paragraph in article['paragraphs']:
            for qa in paragraph['qas']:
                answers = list(dict.fromkeys(a['text'] for a in qa['answers']))
                for a in qa['answers']:
                    assert paragraph['context'][a['answer_start']:a['answer_start']+len(a['text'])] == a['text']
                yield item('xquad:' + article['title'], 'real_reading', qa['question'] + ' Trả lời ngắn gọn theo đoạn văn.',
                           answers[0], paragraph['context'], answers=answers, source='Google DeepMind XQuAD vi',
                           source_id=qa['id'], article=article['title'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5'))
    parser.add_argument('--raw', type=Path, default=Path('runs/quality-v5-20261117/raw/xquad.vi.json'))
    parser.add_argument('--curated', type=Path, default=Path('data/quality_v5_curated.json'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    old = read_json('outputs/instruction-v4-robust/manifest.json')
    tokenizer = load_text_tokenizer(old['tokenizer']['file'], expected_sha256=old['tokenizer']['sha256'])
    ids = old['tokenizer']['special_token_ids']
    datasets = {}; skipped = Counter(); inventory = {}
    for split in ('train', 'val', 'test'):
        rows = list(reading_rows(split, 9000 if split == 'train' else 128))
        rows += list(arithmetic_rows(split))
        rows += list(format_rows(split, 5000 if split == 'train' else 128))
        curated = list(curated_rows(split, args.curated))
        rows += curated * (30 if split == 'train' else 1)
        real = list(xquad_rows(args.raw, split))
        rows += real * (4 if split == 'train' else 1)
        if split == 'train':
            occurrences = Counter()
            with Path(old['split']['files']['train']['file']).open(encoding='utf-8') as stream:
                for line in stream:
                    record = json.loads(line)
                    digest = hashlib.sha256(record['response'].encode()).hexdigest()
                    if record['kind'] == 'closed_book_definition':
                        ordinal = occurrences[digest]
                        occurrences[digest] += 1
                        if ordinal == int(digest[:8], 16) % 16:
                            rows.append({**record, 'kind': 'known', 'group': 'replay:' + digest, 'source': 'v4_train_replay'})
                    elif record['kind'] == 'reading_definition' and int(digest[:8], 16) % 12 == 0:
                        rows.append({**record, 'kind': 'definition_reading', 'group': 'replay_reading:' + digest, 'source': 'v4_train_replay'})
        else:
            for record in read_json(old['evaluation'][split + '_known']['file']):
                rows.append({**record, 'kind': 'known', 'group': 'legacy_known:' + str(record.get('id', len(rows))), 'source': 'v4_legacy_regression'})
            for record in read_json(old['evaluation'][split + '_reading']['file']):
                rows.append({**record, 'kind': 'definition_reading', 'group': 'legacy_reading:' + str(record.get('id', len(rows))), 'source': 'v4_legacy_regression'})
        accepted = []; targets = 0
        for index, record in enumerate(rows):
            try:
                encoded = encode_pair(tokenizer, record['prompt'], record['response'], 512, ids)
            except ValueError as exc:
                if 'exceeds context' not in str(exc):
                    raise
                skipped[split + ':' + record['kind']] += 1
                continue
            targets += int((encoded['targets'] != -100).sum())
            accepted.append({**record, 'id': f'{split}:{index}', 'tokens': len(encoded['input_ids'])})
        random.Random(7301).shuffle(accepted)
        path = args.output / f'{split}.jsonl'
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for record in accepted:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        inventory[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(accepted),
                                expected_targets_with_eos=targets, kinds=dict(Counter(r['kind'] for r in accepted)))
        datasets[split] = accepted
    # Only curated known-intent/replay tasks intentionally share knowledge across splits.
    for kind in ('reading', 'missing', 'arithmetic', 'format', 'real_reading'):
        groups = {s: {r['group'] for r in rows if r['kind'] == kind} for s, rows in datasets.items()}
        assert not (groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test']), kind
    evaluation = {}
    for split in ('val', 'test'):
        suites = defaultdict(list)
        for row in datasets[split]:
            suites[row['kind']].append(row)
        chosen = []
        for kind, rows in sorted(suites.items()):
            # Balanced deterministic subsample; arithmetic includes small problems separately tagged.
            rows.sort(key=lambda r: hashlib.sha256(r['prompt'].encode()).hexdigest())
            chosen.extend(rows[:128] if kind != 'real_reading' else rows)
        path = args.output / f'evaluation-{split}.json'
        write_json(path, chosen)
        evaluation[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(chosen))
    manifest = dict(version='v5-multitask-20261117', task='answer_only_instruction', inference_task='multitask_instruction',
        tokenizer=old['tokenizer'], batch_contract=dict(context_length=512, target_ignore_index=-100),
        split=dict(files=inventory), evaluation=evaluation, skipped_full_examples=dict(skipped),
        sources=dict(xquad_sha256=file_hash(args.raw), curated_sha256=file_hash(args.curated),
                     replay_manifest_sha256=file_hash('outputs/instruction-v4-robust/manifest.json')),
        design=dict(seed=7301, xquad_split='32/8/8 whole articles, hash-sorted titles; custom training split, NOT standard zero-shot benchmark',
                    train_context=512, no_answer_centered_crop=True, retrieval=False,
                    gates=dict(reading_exact_match=.90, arithmetic_exact_match=.95, missing_exact_match=.90, format_exact_match=.90),
                    selection='Mean of reading/missing/arithmetic/format EM, real_reading F1, conversation F1, known F1; report each, no pooled accuracy',
                    test_policy='Evaluate only after checkpoint selection lock; v4 known suite is legacy regression',
                    limitations=['Synthetic skill tests do not establish general conversation quality',
                                 'Conversation tests are held-out wordings of taught intents',
                                 'XQuAD article split does not rule out fact overlap with old Wikipedia pretraining']))
    write_json(args.output / 'manifest.json', manifest)
    print(json.dumps({'split': inventory, 'skipped': dict(skipped)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
