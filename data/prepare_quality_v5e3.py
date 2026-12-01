"""Random-symbol binding prevents solving inverse lookup by memorizing name classes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import string

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import bucket, item
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


def symbol(split, rng):
    while True:
        code = ''.join(rng.choice(string.ascii_uppercase) for _ in range(rng.randint(2, 4))) + f'-{rng.randrange(1000):03d}'
        if bucket('symbol:' + code) == split:
            return code


def symbol_bindings(split, count):
    rng = random.Random(14101 + ['train', 'val', 'test'].index(split))
    seen = set()
    for _ in range(count):
        a, b = symbol(split, rng), symbol(split, rng)
        while b == a: b = symbol(split, rng)
        first, second = rng.sample(['đỏ', 'xanh', 'vàng', 'tím', 'trắng', 'đen', 'cam', 'hồng'], 2)
        group = 'symbol-binding:' + hashlib.sha256(json.dumps([a, b, first, second]).encode()).hexdigest()
        if group in seen: continue
        seen.add(group)
        forms = [f'Mã {a} ứng với màu gì?', f'Cho biết màu được gắn với mã {a}.', f'Tìm màu của mã {a}.',
                 f'Trong bảng, mã {a} có màu nào?', f'Nhãn {a} mang màu gì?', f'Màu đi cùng mã {a} là màu nào?',
                 f'Mã được viết là {a} tương ứng màu nào?', f'Dựa vào bảng, hãy tìm màu liên kết với {a}.']
        qi = rng.randrange(6) if split == 'train' else 6 if split == 'val' else 7
        forward = forms[qi]
        inverse = [f'Mã nào ứng với màu {first}?', f'Cho biết mã được gắn với màu {first}.', f'Tìm mã của màu {first}.',
                   f'Trong bảng, màu {first} có mã nào?', f'Nhãn mang màu {first} được viết thế nào?', f'Mã đi cùng màu {first} là gì?',
                   f'Màu được ghi là {first} tương ứng mã nào?', f'Dựa vào bảng, hãy chép mã liên kết với màu {first}.'][qi]
        for swap in (False, True):
            facts = {a: second if swap else first, b: first if swap else second}
            lines = list(facts.items()); rng.shuffle(lines)
            style = rng.randrange(3)
            context = (' '.join(f'Mã {key} có màu {value}.' for key, value in lines) if style == 0 else
                       '; '.join(f'{key}: {value}' for key, value in lines) + '.' if style == 1 else
                       ' '.join(f'Màu {value} được gắn với mã {key}.' for key, value in lines))
            meta = dict(source='project_counterfactual_symbol_binding', facts=facts, symbols=[a, b], symbol_pool=split)
            yield item(group, 'reading', forward, facts[a], context, **meta, mode='forward', query_symbol=a, query_value=first)
            yield item(group, 'copy', inverse, b if swap else a, context, **meta, mode='inverse', query_symbol=a, query_value=first)
        literal_q = [f'Chép đúng chuỗi: "{a}".', f'Chỉ viết lại nội dung trong dấu ngoặc kép: "{a}".',
                     f'Lặp lại mã sau, giữ nguyên dấu gạch nối: "{a}".', f'Trả lời chỉ bằng chuỗi "{a}".',
                     f'Hãy sao chép từng ký tự của "{a}".', f'Viết nguyên văn mã "{a}", không thêm chữ.',
                     f'Ghi lại chính xác mã được trích: "{a}".', f'Lấy nguyên chuỗi giữa hai dấu ngoặc kép: "{a}".'][qi]
        yield item(group, 'copy', literal_q, a, source='project_random_symbol_copy', symbols=[a], symbol_pool=split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5e3'))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    parent_path = Path('outputs/quality-v5e2/manifest.json'); parent = read_json(parent_path)
    spec = parent['tokenizer']; tokenizer = load_text_tokenizer(spec['file'], expected_sha256=spec['sha256'])
    inventory, evaluation = {}, {}
    for split in ('train', 'val', 'test'):
        old = parent['split']['files'][split]; assert file_hash(old['file']) == old['sha256']
        rows = [json.loads(line) for line in Path(old['file']).read_text(encoding='utf-8').splitlines()]
        new = list(symbol_bindings(split, 10000 if split == 'train' else 128))
        accepted, targets = [], 0
        for i, row in enumerate(rows + new):
            row = dict(row, response=' ' + row['response'].lstrip())
            encoded = encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            targets += int((encoded['targets'] != -100).sum())
            accepted.append(dict(row, id=f'{split}:{i}', tokens=len(encoded['input_ids'])))
        random.Random(14201).shuffle(accepted); path = args.output/(split+'.jsonl')
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for row in accepted: stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        inventory[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(accepted), expected_targets_with_eos=targets,
                                kinds=dict(Counter(r['kind'] for r in accepted)))
        if split != 'train':
            old_eval = parent['evaluation'][split]; assert file_hash(old_eval['file']) == old_eval['sha256']
            chosen = read_json(old_eval['file']) + [dict(r, id=f'{split}:symbol:{i}') for i, r in enumerate(new)]
            path = args.output/f'evaluation-{split}.json'; write_json(path, chosen)
            evaluation[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(chosen))
    design = {**parent['design'], 'revision_reason': 'E phase1 still substitutes memorized single names and misreads alphanumeric codes; add arbitrary symbol copying and swapped bindings.',
              'symbol_split': 'Individual full symbols are hash-split; both swapped mappings stay within their group. Letters/digits/colors remain shared vocabulary.',
              'limitations': parent['design']['limitations'] + ['Random-symbol binding is synthetic; transfer to natural names must be measured, not assumed.']}
    write_json(args.output/'manifest.json', {**parent, 'version': 'v5e3-random-symbol-bindings', 'split': {'files': inventory},
                'evaluation': evaluation, 'design': design, 'parent_manifest_sha256': file_hash(parent_path)})
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
