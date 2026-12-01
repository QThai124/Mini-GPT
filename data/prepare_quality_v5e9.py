"""Development data for revised values, transfer chains and typed missing facts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import MISSING, bucket, item
from data.prepare_quality_v5e import people
from data.prepare_quality_v5e8 import key, form_index, OBJECTS
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json

EVENTS = ['buổi diễn tập', 'buổi chiếu phim', 'buổi trao giải', 'buổi hướng dẫn',
          'buổi kiểm tra', 'buổi tham quan', 'buổi giới thiệu', 'buổi phỏng vấn']
GOODS = ['chiếc bình', 'bộ cốc', 'chiếc túi', 'cuốn sổ', 'chiếc bàn',
         'hộp bút', 'chiếc khăn', 'tấm vé']
CITIES = ['Vinh', 'Huế', 'Đà Lạt', 'Nha Trang', 'Cần Thơ', 'Hải Phòng', 'Hà Nội', 'Đà Nẵng']


def revision_rows(split, count):
    rng = random.Random(24101 + ['train', 'val', 'test'].index(split))
    seen = set()
    while len(seen) < count:
        domain = rng.choice(('time', 'price'))
        target, other = rng.sample(EVENTS if domain == 'time' else GOODS, 2)
        values = (rng.sample(range(6, 23), 3) if domain == 'time'
                  else [n * 500 for n in rng.sample(range(2, 601), 3)])
        a, b, noise = values
        group = key('e9-revision', dict(domain=domain, target=target, other=other,
                    values=sorted((a, b)), noise=noise))
        if group in seen or bucket(group) != split:
            continue
        seen.add(group)
        qi, style = form_index(split, rng), rng.randrange(4)
        def display(value):
            return f'{value} giờ' if domain == 'time' else f'{value:,}'.replace(',', '.') + ' đồng'
        for reverse in (False, True):
            old, current = (b, a) if reverse else (a, b)
            before, after, distractor = map(display, (old, current, noise))
            if domain == 'time':
                contexts = [
                    f'{target.capitalize()} trước đó được hẹn vào {before}. Thông báo mới đổi giờ bắt đầu thành {after}.',
                    f'Lịch hiện hành ghi {target} bắt đầu lúc {after}; mốc {before} trong lịch cũ đã được thay thế.',
                    f'Giờ bắt đầu của {target} được sửa từ {before} sang {after}.',
                    f'{target.capitalize()} có hai bản lịch: bản cũ ghi {before}, bản cập nhật ghi {after}. Bản cập nhật đang được áp dụng.',
                ]
                extra = f'{other.capitalize()} vẫn bắt đầu lúc {distractor}.'
                old_q = [f'{target.capitalize()} ban đầu được hẹn mấy giờ?', f'Trong lịch cũ, {target} bắt đầu lúc nào?',
                    f'Giờ đã bị thay thế của {target} là mấy giờ?', f'Nêu giờ bắt đầu trước khi đổi của {target}.',
                    f'Trước lần điều chỉnh này, người ta dự định bắt đầu {target} vào giờ nào?',
                    f'Mốc giờ ban đầu của {target}, trước khi bị sửa, là gì?'][qi]
                new_q = [f'Bây giờ {target} bắt đầu lúc mấy giờ?', f'Giờ mới của {target} là gì?',
                    f'Theo lịch đang áp dụng, {target} bắt đầu lúc nào?', f'Nêu giờ bắt đầu sau khi đổi của {target}.',
                    f'Sau lần điều chỉnh này, giờ nào có hiệu lực cho {target}?',
                    f'Mốc giờ nào cần được dùng hiện nay cho {target}?'][qi]
            else:
                contexts = [
                    f'{target.capitalize()} có giá cũ {before}. Từ hôm nay giá được đổi thành {after}.',
                    f'Giá đang áp dụng của {target} là {after}; mức {before} trước đây đã hết hiệu lực.',
                    f'Cửa hàng sửa giá {target} từ {before} sang {after}.',
                    f'Bảng giá trước ghi {target}: {before}. Bảng giá thay thế ghi {target}: {after}. Khách thanh toán theo bảng thay thế.',
                ]
                extra = f'Giá của {other} vẫn là {distractor}.'
                old_q = [f'{target.capitalize()} trước đây có giá bao nhiêu?', f'Giá cũ của {target} là bao nhiêu?',
                    f'Mức giá đã bị thay thế của {target} là gì?', f'Nêu giá {target} trước lần sửa này.',
                    f'Trước lần điều chỉnh này, {target} được niêm yết với giá nào?',
                    f'Mức giá ban đầu của {target}, trước khi đổi, là bao nhiêu?'][qi]
                new_q = [f'Hiện nay {target} có giá bao nhiêu?', f'Giá mới của {target} là bao nhiêu?',
                    f'Mức giá đang áp dụng cho {target} là gì?', f'Nêu giá {target} sau lần sửa này.',
                    f'Sau lần điều chỉnh này, khách mua {target} phải trả mức giá nào?',
                    f'Mức giá nào hiện có hiệu lực đối với {target}?'][qi]
            context = contexts[style] + ' ' + extra if len(seen) % 2 else extra + ' ' + contexts[style]
            for mode, question, response in (('old', old_q, before), ('current', new_q, after)):
                yield item(group, 'reading', question, response, context,
                    source='project_revised_values_e9', domain=domain, mode=mode, reverse=reverse,
                    question_form=qi, context_form=style,
                    facts=dict(old=before, current=after, target=target, distractor=distractor, other=other))


def chain_rows(split, count):
    rng = random.Random(24201 + ['train', 'val', 'test'].index(split))
    seen = set()
    while len(seen) < count:
        a, middle, c, observer = people(split, rng, 4)
        obj, other = rng.sample(OBJECTS, 2)
        group = key('e9-chain', dict(people=sorted((a, middle, c, observer)), objects=sorted((obj, other))))
        if group in seen:
            continue
        seen.add(group)
        qi, style = form_index(split, rng), rng.randrange(4)
        for reverse in (False, True):
            initial, current = (c, a) if reverse else (a, c)
            contexts = [
                f'Lúc đầu {initial} giữ {obj}. {initial} đưa {obj} cho {middle}. Tiếp đó {middle} giao chính {obj} ấy cho {current}.',
                f'{current} là người giữ {obj} sau cùng, nhận từ {middle}. Trước đó {middle} đã nhận {obj} từ chủ ban đầu là {initial}.',
                f'{initial} đang có {obj} thì trao cho {middle}. {middle} không giữ lại mà chuyển ngay {obj} cho {current}.',
                f'Ban đầu {obj} thuộc về {initial}; sau lần chuyển thứ nhất, {middle} giữ nó; sau lần chuyển thứ hai, {current} giữ nó.',
            ]
            extra = f'{observer} giữ {other} suốt thời gian đó và không nhận {obj}.'
            context = contexts[style] + ' ' + extra if len(seen) % 2 else extra + ' ' + contexts[style]
            questions = {
                'initial': [f'Ai giữ {obj} đầu tiên?', f'Ban đầu {obj} do ai giữ?',
                    f'Trước lần trao thứ nhất, ai có {obj}?', f'Nêu tên người giữ {obj} trước các lần chuyển.',
                    f'Quay lại thời điểm chưa diễn ra lần trao nào, {obj} nằm trong tay ai?',
                    f'Người có {obj} ngay từ đầu câu chuyện là ai?'],
                'middle': [f'Ai nhận {obj} ở lần trao thứ nhất?', f'Người giữ {obj} giữa hai lần trao là ai?',
                    f'Trước lần chuyển thứ hai, {obj} do ai giữ?', f'Nêu người nhận rồi chuyển tiếp {obj}.',
                    f'Giữa người đầu tiên và người cuối cùng, ai đã cầm {obj}?',
                    f'{obj.capitalize()} đã qua tay người trung gian nào?'],
                'current': [f'Ai giữ {obj} cuối cùng?', f'Sau hai lần chuyển, {obj} do ai giữ?',
                    f'Kết thúc câu chuyện, ai có {obj}?', f'Nêu người đang giữ {obj} sau lần trao thứ hai.',
                    f'Khi tất cả các lần trao đã xong, {obj} nằm trong tay người nào?',
                    f'Người có {obj} ở cuối câu chuyện là ai?'],
            }
            facts = dict(initial=initial, middle=middle, current=current, observer=observer, object=obj, other_object=other)
            for mode in ('initial', 'middle', 'current'):
                yield item(group, 'reading', questions[mode][qi], facts[mode], context,
                    source='project_transfer_chain_e9', facts=facts, mode=mode, reverse=reverse,
                    question_form=qi, context_form=style, entity_pool=split)


def typed_missing_rows(split, count):
    rng = random.Random(24301 + ['train', 'val', 'test'].index(split))
    seen = set()
    while len(seen) < count:
        driver, clerk = people(split, rng, 2)
        origin, destination = rng.sample(CITIES, 2)
        hour, seats = rng.randrange(6, 23), rng.choice((16, 24, 29, 35, 45))
        group = key('e9-typed-missing', dict(driver=driver, clerk=clerk, origin=origin,
                    destination=destination, hour=hour, seats=seats))
        if group in seen:
            continue
        seen.add(group)
        qi, style = form_index(split, rng), rng.randrange(4)
        common = f'Xe chạy từ {origin} tới {destination}, khởi hành lúc {hour} giờ và có {seats} chỗ. {clerk} phụ trách bán vé.'
        supplied = [f'Người lái xe tên {driver}.', f'{driver} là người cầm lái.',
                    f'Chuyến xe do {driver} điều khiển.', f'Tài xế của chuyến xe là {driver}.'][style]
        driver_q = [f'Ai lái chuyến xe này?', 'Người điều khiển xe tên gì?', 'Cho biết tên tài xế của chuyến xe.',
                    'Người cầm lái chuyến xe là ai?', 'Hãy tìm tên người chịu trách nhiệm lái xe trong đoạn.',
                    'Tên của người trực tiếp điều khiển chuyến xe là gì?'][qi]
        origin_q = ['Xe xuất phát ở đâu?', 'Thành phố khởi hành là nơi nào?', 'Cho biết điểm xuất phát của xe.',
                    'Chuyến xe bắt đầu tại đâu?', 'Địa điểm bắt đầu hành trình được nêu là nơi nào?',
                    'Tên thành phố mà xe rời đi khi khởi hành là gì?'][qi]
        for present in (True, False):
            context = (supplied + ' ' + common if len(seen) % 2 else common + ' ' + supplied) if present else common
            facts = dict(driver=driver if present else None, clerk=clerk, origin=origin, destination=destination)
            for mode, question, response in (('driver', driver_q, driver if present else MISSING), ('origin', origin_q, origin)):
                yield item(group, 'missing' if mode == 'driver' and not present else 'reading',
                    question, response, context, source='project_typed_missing_e9', facts=facts,
                    mode=mode, driver_present=present, question_form=qi, context_form=style, entity_pool=split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5e9b'))
    parser.add_argument('--groups', type=int, default=4000)
    args = parser.parse_args()
    if not 1 <= args.groups <= 10000:
        raise ValueError('groups must be in [1,10000]')
    args.output.mkdir(parents=True, exist_ok=False)
    parent_path = Path('outputs/quality-v5e8/manifest.json'); parent = read_json(parent_path)
    spec = parent['tokenizer']; tokenizer = load_text_tokenizer(spec['file'], expected_sha256=spec['sha256'])
    inventory, evaluation = {}, {}
    for split in ('train', 'val', 'test'):
        old = parent['split']['files'][split]; assert file_hash(old['file']) == old['sha256']
        rows = [json.loads(line) for line in Path(old['file']).read_text(encoding='utf-8').splitlines()]
        count = args.groups if split == 'train' else 64
        # Two revision groups per chain/missing group: 8+6+4 = 18 new rows.
        new = [*revision_rows(split, count*2), *chain_rows(split, count), *typed_missing_rows(split, count)]
        accepted, targets = [], 0
        for i, row in enumerate(rows + new):
            row = dict(row, response=' '+row['response'].lstrip())
            encoded = encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            targets += int((encoded['targets'] != -100).sum())
            accepted.append(dict(row, id=f'{split}:{i}', tokens=len(encoded['input_ids'])))
        random.Random(24401).shuffle(accepted); path = args.output/(split+'.jsonl')
        with path.open('x', encoding='utf-8', newline='\n') as f:
            for row in accepted: f.write(json.dumps(row, ensure_ascii=False)+'\n')
        inventory[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(accepted),
            expected_targets_with_eos=targets, kinds=dict(Counter(r['kind'] for r in accepted)))
        if split != 'train':
            old_eval = parent['evaluation'][split]; assert file_hash(old_eval['file']) == old_eval['sha256']
            cases = read_json(old_eval['file']) + [dict(r, id=f'{split}:temporal:{i}') for i, r in enumerate(new)]
            path = args.output/f'evaluation-{split}.json'; write_json(path, cases)
            evaluation[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(cases))
    design = {**parent['design'],
        'revision_reason': 'Prior natural development reveals old/current value confusion, transfer-chain failure and treating a place or ticket clerk as an absent driver.',
        'temporal_and_missing': 'Both directions of revised values stay in a hash group. Chains use disjoint name pools and reverse endpoints. Driver present/absent keeps ticket clerk and origin as distractors/controls.',
        'limitations': parent['design']['limitations'] + ['E9 is procedural data informed by development failures, including review11; no broad generalization or blind-test claim.']}
    write_json(args.output/'manifest.json', {**parent, 'version':'v5e9-revised-values-transfer-chains',
        'split':{'files':inventory}, 'evaluation':evaluation, 'design':design, 'parent_manifest_sha256':file_hash(parent_path)})
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
