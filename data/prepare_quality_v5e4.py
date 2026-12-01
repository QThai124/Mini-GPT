"""Evidence calibration with varied wording and matched missing-attribute contexts."""
import argparse
from collections import Counter
from pathlib import Path
import json
import random

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import bucket, item, MISSING
from data.prepare_quality_v5d import UNKNOWN
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


QUESTIONS = {
    'product': [
        'Công ty {n} sản xuất gì?', 'Hãng {n} làm mặt hàng nào?',
        'Sản phẩm chính của {n} là gì?', '{n} chuyên làm ra thứ gì?',
        'Bạn có thông tin về sản phẩm của {n} không?', 'Cho biết mặt hàng do {n} chế tạo.',
        'Tôi muốn biết {n} sản xuất loại hàng nào.', 'Hãy nêu sản phẩm mà hãng {n} làm ra.',
        'Mặt hàng của nhà sản xuất {n} là gì?', 'Hãng sản xuất {n} cung cấp mặt hàng nào?',
    ],
    'year': [
        'Công ty {n} thành lập năm nào?', 'Hãng {n} ra đời vào năm bao nhiêu?',
        '{n} bắt đầu hoạt động từ năm nào?', 'Năm thành lập của {n} là năm nào?',
        'Bạn biết {n} được thành lập vào năm nào không?', 'Cho biết năm ra đời của hãng {n}.',
        'Tôi muốn biết công ty {n} ra đời năm nào.', 'Hãy nêu năm thành lập hãng {n}.',
        'Công ty mang tên {n} được lập vào năm bao nhiêu?', 'Thời điểm ra đời của hãng {n} thuộc năm nào?',
    ],
    'city': [
        'Trụ sở công ty {n} ở đâu?', 'Hãng {n} đặt trụ sở ở thành phố nào?',
        'Công ty {n} có trụ sở tại đâu?', 'Thành phố đặt trụ sở của {n} tên gì?',
        'Bạn biết trụ sở hãng {n} ở đâu không?', 'Cho biết nơi đặt trụ sở công ty {n}.',
        'Tôi muốn biết trụ sở của {n} nằm ở thành phố nào.', 'Hãy nêu thành phố có trụ sở của {n}.',
        'Trụ sở của hãng mang tên {n} thuộc thành phố nào?', 'Địa điểm đặt trụ sở của công ty {n} là đâu?',
    ],
}


def calibration_rows(split, count):
    """Each entity has the same question with absent, sufficient and partial evidence.

    Partial contexts also answer other questions, preventing a context-format cue
    from determining answerability. All variants of an entity stay in one split.
    """
    rng = random.Random(16101 + ['train', 'val', 'test'].index(split))
    syllables = ['bel', 'cor', 'dav', 'fen', 'gim', 'hul', 'jax', 'kir', 'lom',
                 'nur', 'pel', 'qav', 'rin', 'sur', 'tem', 'vax', 'wex', 'zal']
    seen = set()
    while len(seen) < count:
        name = ''.join(rng.choice(syllables) for _ in range(4)).capitalize()
        group = 'fictional-company:' + name
        if bucket(group) != split or name in seen:
            continue
        seen.add(name)
        facts = dict(product=rng.choice(['giày', 'bàn ghế', 'bút chì', 'đồ chơi', 'cốc thủy tinh', 'áo khoác', 'sách', 'đèn bàn']),
                     year=str(rng.randint(1940, 2020)),
                     city=rng.choice(['Huế', 'Vinh', 'Hà Nội', 'Đà Nẵng', 'Cần Thơ', 'Đà Lạt', 'Hải Phòng', 'Nha Trang']))
        clauses = dict(product=f'chuyên sản xuất {facts["product"]}',
                       year=f'được thành lập vào năm {facts["year"]}',
                       city=f'đặt trụ sở tại {facts["city"]}')
        # Every context has two attributes and the same narrative format.
        contexts = {}
        for omitted in facts:
            keys = [k for k in facts if k != omitted]; rng.shuffle(keys)
            contexts[omitted] = ' '.join(f'Công ty {name} {clauses[k]}.' for k in keys)
        for attribute in facts:
            qi = rng.randrange(8) if split == 'train' else 8 if split == 'val' else 9
            question = QUESTIONS[attribute][qi].format(n=name)
            meta = dict(source='project_varied_evidence_calibration', fictional=True,
                        entity=name, entity_pool=split, attribute=attribute, question_form=qi)
            yield item(group, 'uncertainty', question, UNKNOWN, **meta, facts={}, evidence='absent')
            for omitted, context in contexts.items():
                available = {k: v for k, v in facts.items() if k != omitted}
                missing = attribute == omitted
                yield item(group, 'missing' if missing else 'reading', question,
                           MISSING if missing else facts[attribute], context,
                           **meta, facts=available, evidence='missing' if missing else 'sufficient')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5e4'))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    parent_path = Path('outputs/quality-v5e3/manifest.json'); parent = read_json(parent_path)
    spec = parent['tokenizer']; tokenizer = load_text_tokenizer(spec['file'], expected_sha256=spec['sha256'])
    inventory, evaluation = {}, {}
    for split in ('train', 'val', 'test'):
        old = parent['split']['files'][split]; assert file_hash(old['file']) == old['sha256']
        rows = [json.loads(line) for line in Path(old['file']).read_text(encoding='utf-8').splitlines()]
        new = list(calibration_rows(split, 4000 if split == 'train' else 64))
        accepted, targets = [], 0
        for i, row in enumerate(rows + new):
            row = dict(row, response=' ' + row['response'].lstrip())
            encoded = encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            targets += int((encoded['targets'] != -100).sum())
            accepted.append(dict(row, id=f'{split}:{i}', tokens=len(encoded['input_ids'])))
        random.Random(16201).shuffle(accepted); path = args.output/(split+'.jsonl')
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for row in accepted: stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        inventory[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(accepted),
            expected_targets_with_eos=targets, kinds=dict(Counter(r['kind'] for r in accepted)))
        if split != 'train':
            old_eval = parent['evaluation'][split]; assert file_hash(old_eval['file']) == old_eval['sha256']
            chosen = read_json(old_eval['file']) + [dict(r, id=f'{split}:calibration:{i}') for i, r in enumerate(new)]
            path = args.output/f'evaluation-{split}.json'; write_json(path, chosen)
            evaluation[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(chosen))
    design = {**parent['design'],
        'revision_reason': 'Development review found wording-dependent abstention and invented missing company attributes.',
        'calibration_split': 'Whole fictional company names hash-split using the D name key; question forms 0..7 train, 8 val, 9 test. Contexts answer two attributes and omit one.',
        'limitations': parent['design']['limitations'] + [
            'Synthetic fictional-company calibration is not calibrated confidence on arbitrary real-world questions.',
            'Shared products, cities, years and narrative structures; name/question holdout does not imply broad language generalization.']}
    write_json(args.output/'manifest.json', {**parent, 'version': 'v5e4-varied-evidence-calibration',
        'split': {'files': inventory}, 'evaluation': evaluation, 'design': design,
        'parent_manifest_sha256': file_hash(parent_path)})
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
