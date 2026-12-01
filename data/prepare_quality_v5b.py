"""Repair task shortcuts, expose digit structure, and add filtered translated QA."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from tokenizers import Regex, pre_tokenizers

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import bucket, item, reading_rows, format_rows, xquad_rows
from data.vi_tokenizer import load_text_tokenizer
from scripts.train_instruction import check_resegmentation
from train.common import file_hash, read_json, write_json


def digit_tokenizer(parent, target):
    tokenizer = load_text_tokenizer(parent)
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([tokenizer.pre_tokenizer,
        pre_tokenizers.Split(Regex('[0-9]'), behavior='isolated')])
    tokenizer.save(str(target))
    check_resegmentation(parent, target, file_hash(parent))
    return load_text_tokenizer(target)


def repaired_reading(split, count):
    rng = random.Random({'train': 8201, 'val': 8202, 'test': 8203}[split])
    forms = {
        'age': ['Hãy nêu tuổi của {n}.', 'Người tên {n} có số tuổi là bao nhiêu?', '{n} hiện bao nhiêu tuổi?', 'Cho tôi biết tuổi của {n}.'],
        'job': ['{n} làm công việc gì?', 'Hãy nêu nghề của {n}.', 'Công việc của người tên {n} là gì?', 'Cho tôi biết nghề nghiệp của {n}.'],
        'city': ['Hãy nêu thành phố nơi {n} sống.', 'Người tên {n} ở thành phố nào?', 'Cho tôi biết nơi sinh sống của {n}.', '{n} đang ở đâu?'],
        'color': ['Cho tôi biết màu ưa thích của {n}.', 'Người tên {n} thích màu nào?', 'Hãy nêu màu sắc mà {n} thích.', 'Màu nào được {n} yêu thích?'],
    }
    for row in reading_rows(split, count):
        head, question = row['prompt'].split('\nCâu hỏi: ', 1)
        question = question.removesuffix('\nTrả lời:').replace(' Chỉ trả lời thông tin được hỏi.', '')
        if split == 'train' and (row['kind'] == 'reading' or row.get('negative_type') == 'absent_entity') and rng.random() < .6:
            name = row['entities'][row['target_position']] if row['kind'] == 'reading' else row['queried_entity']
            question = rng.choice(forms[row['attribute']]).format(n=name)
        # Exactly the same instruction distribution for positive and negative cases.
        if row['kind'] == 'reading':
            suffix = rng.choice(['', ' Chỉ trả lời thông tin được hỏi.', ' Trả lời ngắn gọn theo đoạn văn.'])
        row['prompt'] = head + '\nCâu hỏi: ' + question + suffix + '\nTrả lời:'
        yield row


def extra_math(count):
    rng = random.Random(8301)
    seen = set(); emitted = 0
    while emitted < count:
        op = rng.choice(['cộng', 'trừ', 'nhân'])
        limit = 30 if op == 'nhân' else rng.choice([99, 999])
        a, b = rng.randint(0, limit), rng.randint(0, limit)
        group = f'math:{op}:{min(a,b)}:{max(a,b)}' if op != 'trừ' else f'math:{op}:{a}:{b}'
        if bucket(group) != 'train' or (group, a) in seen:
            continue
        seen.add((group, a))
        result = a+b if op == 'cộng' else a-b if op == 'trừ' else a*b
        symbol = {'cộng': '+', 'trừ': '-', 'nhân': '×'}[op]
        form = rng.choice(['{a}{symbol}{b} bằng bao nhiêu?', 'Tính kết quả: {a} {op} {b}.',
                           'Giải phép tính {a} {symbol} {b}.', '{a} {op} {b} = ?'])
        yield item(group, 'arithmetic', form.format(a=a, b=b, op=op, symbol=symbol), str(result),
                   operands=[a,b], operation=op, source='project_verified_arithmetic')
        emitted += 1


def translated_qa(path, xquad_path):
    xquad = read_json(xquad_path)['data']
    norm = lambda s: re.sub(r'\W+', ' ', s.replace('_', ' ').casefold()).strip()
    excluded_titles = {norm(a['title']) for a in xquad}
    excluded_ids = {q['id'] for a in xquad for p in a['paragraphs'] for q in p['qas']}
    # Long shared text is an additional exclusion guard beyond source title/ID.
    def shingles(text):
        words = norm(text).split()
        return {' '.join(words[i:i+24]) for i in range(max(0, len(words)-23))}
    excluded_chunks = set().union(*(shingles(p['context']) for a in xquad for p in a['paragraphs']))
    for article in read_json(path)['data']:
        if norm(article['title']) in excluded_titles:
            continue
        group = 'translated_squad:' + norm(article['title'])
        split = bucket(group)
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            if shingles(context) & excluded_chunks:
                continue
            for qa in paragraph['qas']:
                if qa['id'] in excluded_ids:
                    continue
                answers = [a['text'].strip() for a in qa['answers'] if a['text'].strip() and a['text'].strip() in context]
                if not answers or len(qa['question']) < 8:
                    continue
                # Original MT alignment can be broken; accept only a literal answer span.
                yield split, item(group, 'translated_reading', qa['question'] + ' Trả lời ngắn gọn theo đoạn văn.', answers[0], context,
                    answers=list(dict.fromkeys(answers)), article=article['title'], source_id=qa['id'],
                    source='MLQA machine-translated SQuAD TRAIN; CC BY-SA 3.0; not human-translated QA')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/quality-v5b'))
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    parent = read_json('outputs/quality-v5a/manifest.json')
    path = args.output/'tokenizer.json'
    tokenizer = digit_tokenizer(parent['tokenizer']['file'], path)
    spec = {**parent['tokenizer'], 'file': path.as_posix(), 'sha256': file_hash(path),
            'resegmentation': 'ASCII digits isolated; original vocabulary IDs/merges preserved',
            'parent_tokenizer_sha256': parent['tokenizer']['sha256']}
    translated = defaultdict(list)
    for split, row in translated_qa('runs/quality-v5-20261117/raw/mlqa-vi_squad-translate-train-train-v1.1.json',
                                   'runs/quality-v5-20261117/raw/xquad.vi.json'):
        translated[split].append(row)
    datasets = {}; inventory = {}; skipped = Counter(); evaluation = {}
    for split in ('train', 'val', 'test'):
        rows = [json.loads(line) for line in Path(parent['split']['files'][split]['file']).read_text(encoding='utf-8').splitlines()]
        # Rebuild reading without the detectable positive-only suffix.
        rows = [r for r in rows if r['kind'] not in ('reading', 'missing', 'format', 'real_reading')]
        rows += list(repaired_reading(split, 16000 if split == 'train' else 128))
        rows += list(format_rows(split, 10000 if split == 'train' else 128))
        if split == 'train':
            rows += list(extra_math(16000))
        # Human XQuAD examples retain full paragraphs and their original article partition.
        rows += list(xquad_rows(Path('runs/quality-v5-20261117/raw/xquad.vi.json'), split)) * (12 if split == 'train' else 1)
        mt = sorted(translated[split], key=lambda r: hashlib.sha256(r['source_id'].encode()).hexdigest())
        mt_limit = 30000 if split == 'train' else 256
        mt_added = 0
        for row in mt:
            try:
                encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            except ValueError:
                skipped[split+':translated_reading'] += 1
                continue
            rows.append(row); mt_added += 1
            if mt_added == mt_limit:
                break
        accepted = []; targets = 0
        for index, row in enumerate(rows):
            try:
                encoded = encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            except ValueError as exc:
                if 'exceeds context' not in str(exc):
                    raise
                skipped[split+':'+row['kind']] += 1
                continue
            targets += int((encoded['targets'] != -100).sum())
            accepted.append({**row, 'id': f'{split}:{index}', 'tokens': len(encoded['input_ids'])})
        random.Random(8401).shuffle(accepted)
        file = args.output/(split+'.jsonl')
        with file.open('w', encoding='utf-8', newline='\n') as stream:
            for row in accepted:
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        inventory[split] = dict(file=file.as_posix(), sha256=file_hash(file), examples=len(accepted),
            expected_targets_with_eos=targets, kinds=dict(Counter(r['kind'] for r in accepted)))
        datasets[split] = accepted
        if split != 'train':
            groups = defaultdict(list)
            for row in accepted:
                groups[row['kind']].append(row)
            chosen = []
            for kind, group in sorted(groups.items()):
                group.sort(key=lambda r: hashlib.sha256(r['prompt'].encode()).hexdigest())
                chosen.extend(group if kind == 'real_reading' else group[:128])
            file = args.output/f'evaluation-{split}.json'; write_json(file, chosen)
            evaluation[split] = dict(file=file.as_posix(), sha256=file_hash(file), examples=len(chosen))
    for kind in ('reading', 'missing', 'arithmetic', 'format', 'real_reading', 'translated_reading'):
        groups = {s: {r['group'] for r in rows if r['kind'] == kind} for s, rows in datasets.items()}
        assert not(groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test']), kind
    design = {**parent['design'], 'revision_reason': 'v5a exposed positive-only instruction shortcut, short-answer underweighting and opaque integer BPE tokens',
              'loss_reduction': 'sequence_mean: each example equal weight, token NLL still reported separately',
              'missing_instruction_balance': 'identical suffix for paired answerable/missing cases; same question variants for present/absent entities',
              'selection': 'Mean of 4 synthetic skill EM and F1 for human/translated QA, conversation and legacy regressions; report every component',
              'translated_data': '30k eligible machine-translated SQuAD training questions, custom article groups; not MLQA test. Exclude XQuAD title/ID/24-word overlaps.',
              'limitations': parent['design']['limitations'] + ['Translated SQuAD has translation noise; literal answer spans checked, semantic correctness not guaranteed']}
    write_json(args.output/'manifest.json', {**parent, 'version': 'v5b-balanced-digit-reading', 'tokenizer': spec,
        'split': {'files': inventory}, 'evaluation': evaluation, 'skipped_full_examples': dict(skipped), 'design': design,
        'parent_manifest_sha256': file_hash('outputs/quality-v5a/manifest.json'),
        'translated_source_sha256': file_hash('runs/quality-v5-20261117/raw/mlqa-vi_squad-translate-train-train-v1.1.json')})
    print(json.dumps({'split': inventory, 'skipped': dict(skipped)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
