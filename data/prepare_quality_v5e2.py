"""Controlled polarity and role contrasts, preserving all previous evaluation cases."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import bucket, item, MISSING
from data.prepare_quality_v5e import people
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json

PLACES = ['thư viện', 'bảo tàng', 'phòng đọc', 'nhà triển lãm', 'cửa hàng sách', 'phòng học', 'khu vui chơi', 'nhà văn hóa']
ACTIONS = ['mang đồ ăn vào', 'chụp ảnh', 'sử dụng điện thoại', 'nói chuyện', 'mang nước vào', 'quay phim']
DAYS = ['thứ Hai', 'thứ Ba', 'thứ Tư', 'thứ Năm', 'thứ Sáu', 'thứ Bảy', 'Chủ nhật']
EVENTS = ['buổi tham quan', 'buổi biểu diễn', 'cuộc họp', 'buổi tập', 'buổi thi đấu', 'buổi triển lãm']
REASONS = ['mưa lớn', 'sửa chữa địa điểm', 'mất điện', 'thời tiết xấu', 'thiếu phương tiện']


def group_key(prefix, facts):
    return prefix + ':' + hashlib.sha256(json.dumps(facts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def wording(split, rng, forms):
    return rng.choice(forms[:4]) if split == 'train' else forms[4] if split == 'val' else forms[5]


def rule_contrasts(split, count):
    """Only the polarity changes within a pair; names, question and facts match."""
    rng = random.Random(13101 + ['train', 'val', 'test'].index(split))
    seen = set()
    while len(seen) < count:
        place, action = rng.choice(PLACES), rng.choice(ACTIONS)
        start, end = rng.randint(6, 11), rng.randint(15, 23)
        day = rng.choice(DAYS)
        facts = dict(place=place, action=action, start=start, end=end, day=day)
        group = group_key('polarity-hours', facts)
        if bucket(group) != split or group in seen:
            continue
        seen.add(group)
        question = wording(split, rng, [f'Khách có được {action} không?', f'Quy định về việc {action} là gì?',
            f'Có cho phép khách {action} không?', f'Khách được phép {action} chứ?',
            f'Theo quy định trên, khách có thể {action} hay không?', f'Việc {action} được cho phép hay bị cấm?'])
        sum_q = wording(split, rng, ['Tóm tắt giờ mở cửa và quy định bằng hai câu.', 'Viết hai câu nêu thời gian mở cửa và điều khách được làm hoặc không được làm.',
            'Nêu ngắn gọn lịch hoạt động và quy định đối với khách.', 'Tóm tắt đủ thời gian, ngày và quy định trong đoạn.',
            'Hãy trình bày hai ý: giờ hoạt động và quy định dành cho khách.', 'Dùng hai câu để tóm lược lịch mở cửa cùng quy định.'])
        for allowed in (True, False):
            rule = ('được phép ' if allowed else 'không được phép ') + action
            styles = [f'{place.capitalize()} mở cửa từ {start} giờ đến {end} giờ vào {day}. Khách {rule}.',
                      f'Vào {day}, {place} mở lúc {start} giờ và đóng lúc {end} giờ. Quy định: khách {rule}.',
                      f'Lịch của {place} vào {day}: {start} giờ đến {end} giờ. Khách {rule}.',
                      f'Khách {rule}. {place.capitalize()} hoạt động từ {start} giờ đến {end} giờ vào {day}.']
            context = styles[len(seen) % len(styles)]
            meta = dict(source='project_counterfactual_policy', facts={**facts, 'allowed': allowed}, polarity=allowed)
            answer = ('Có. ' if allowed else 'Không. ') + f'Khách {rule}.'
            yield item(group, 'reading', question, answer, context, **meta, mode='policy')
            yield item(group, 'summary', sum_q,
                       f'{place.capitalize()} mở cửa từ {start} giờ đến {end} giờ vào {day}. Khách {rule}.',
                       context, **meta, mode='summary')
            # Missing-ticket question is identical for both polarities.
            yield item(group, 'missing', 'Giá vé vào đây là bao nhiêu?', MISSING, context, **meta, mode='missing_price')


def schedule_contrasts(split, count):
    rng = random.Random(13201 + ['train', 'val', 'test'].index(split))
    seen = set()
    while len(seen) < count:
        event, reason = rng.choice(EVENTS), rng.choice(REASONS)
        old, new = rng.sample(DAYS, 2)
        place = rng.choice(PLACES)
        facts = dict(event=event, reason=reason, old=old, new=new, place=place)
        group = group_key('reschedule', facts)
        if bucket(group) != split or group in seen:
            continue
        seen.add(group)
        context = rng.choice([
            f'{event.capitalize()} dự kiến diễn ra vào {old} tại {place}. Do {reason}, ban tổ chức chuyển sự kiện sang {new}.',
            f'Vì {reason}, {event} tại {place} được dời từ {old} sang {new}.',
            f'Lịch ban đầu của {event} tại {place} là {old}. Sự kiện được chuyển sang {new} vì {reason}.'])
        questions = [wording(split, rng, [f'{event.capitalize()} sẽ diễn ra vào ngày nào sau khi đổi lịch?', 'Lịch mới là ngày nào?',
            'Sự kiện được chuyển sang ngày nào?', 'Cho biết ngày diễn ra sau khi điều chỉnh.', 'Ngày diễn ra theo lịch đã điều chỉnh là ngày nào?', 'Sự kiện sẽ tổ chức vào ngày nào theo lịch mới?']),
            wording(split, rng, ['Ngày dự kiến ban đầu là ngày nào?', 'Sự kiện ban đầu được lên lịch vào ngày nào?',
                'Trước khi đổi lịch, sự kiện diễn ra vào ngày nào?', 'Nêu ngày trong kế hoạch cũ.', 'Ngày nào được ghi trong kế hoạch ban đầu?', 'Lịch trước khi thay đổi là ngày nào?']),
            wording(split, rng, ['Tại sao phải đổi lịch?', 'Nguyên nhân chuyển ngày tổ chức là gì?', 'Vì sao sự kiện bị dời ngày?',
                'Nêu lý do thay đổi lịch.', 'Việc điều chỉnh lịch xuất phát từ lý do gì?', 'Điều gì khiến lịch tổ chức thay đổi?'])]
        meta = dict(source='project_schedule_evidence', facts=facts)
        for mode, question, answer in zip(('new', 'old', 'reason'), questions, (new, old, reason)):
            yield item(group, 'reading', question, answer, context, **meta, mode=mode)
        q = wording(split, rng, ['Tóm tắt nguyên nhân và lịch mới bằng một câu.', 'Nêu lý do thay đổi và ngày tổ chức mới.',
            'Viết một câu tóm tắt việc dời lịch.', 'Tóm tắt cả lý do lẫn ngày mới của sự kiện.',
            'Cho biết ngắn gọn vì sao lịch đổi và sự kiện diễn ra khi nào.', 'Tóm lược lý do điều chỉnh cùng ngày diễn ra sau điều chỉnh.'])
        yield item(group, 'summary', q, f'{event.capitalize()} được chuyển sang {new} vì {reason}.', context, **meta, mode='summary')


def role_contrasts(split, count):
    rng = random.Random(13301 + ['train', 'val', 'test'].index(split))
    for index in range(count):
        giver, recipient, observer = people(split, rng, 3)
        obj = rng.choice(['một quyển sách', 'một cây bút', 'một bó hoa', 'một cuốn vở', 'một chiếc thước', 'một hộp kẹo'])
        verb = rng.choice(['tặng', 'đưa', 'gửi'])
        group = group_key('role-pair', [split, giver, recipient, observer, obj, verb])
        giver_q = wording(split, rng, ['Ai là người trao món đồ?', 'Ai đã chuyển món đồ cho người kia?',
            'Nêu tên người đưa món đồ.', 'Người tặng món đồ tên gì?', 'Tên người trao món đồ là gì?', 'Hãy tìm người đã đưa món đồ.'])
        # Avoid implying a gift for the neutral verbs.
        if verb != 'tặng' and giver_q == 'Người tặng món đồ tên gì?':
            giver_q = 'Người trao món đồ tên gì?'
        recipient_q = wording(split, rng, ['Ai là người nhận món đồ?', 'Món đồ được trao cho ai?',
            'Nêu tên người nhận.', 'Người được nhận món đồ là ai?', 'Món đồ được người nào nhận?', 'Hãy tìm tên người nhận món đồ trong đoạn.'])
        for reverse in (False, True):
            a, b = (recipient, giver) if reverse else (giver, recipient)
            context = rng.choice([f'{a} {verb} {obj} cho {b}. {observer} đứng bên cạnh.',
                                  f'{b} nhận {obj} do {a} {verb}. {observer} chứng kiến việc đó.'])
            facts = dict(giver=a, recipient=b, observer=observer, object=obj, verb=verb)
            meta = dict(source='project_counterfactual_roles', facts=facts, entity_pool=split)
            yield item(group, 'reading', giver_q, a, context, **meta, mode='giver')
            yield item(group, 'reading', recipient_q, b, context, **meta, mode='recipient')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5e2'))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    parent_path = Path('outputs/quality-v5e/manifest.json'); parent = read_json(parent_path)
    spec = parent['tokenizer']; tokenizer = load_text_tokenizer(spec['file'], expected_sha256=spec['sha256'])
    inventory, evaluation = {}, {}
    for split in ('train', 'val', 'test'):
        old = parent['split']['files'][split]; assert file_hash(old['file']) == old['sha256']
        rows = [json.loads(line) for line in Path(old['file']).read_text(encoding='utf-8').splitlines()]
        count = 4000 if split == 'train' else 64
        new = [*rule_contrasts(split, count), *schedule_contrasts(split, count), *role_contrasts(split, count)]
        accepted, targets = [], 0
        for i, row in enumerate(rows + new):
            row = dict(row, response=' ' + row['response'].lstrip())
            encoded = encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            targets += int((encoded['targets'] != -100).sum())
            accepted.append(dict(row, id=f'{split}:{i}', tokens=len(encoded['input_ids'])))
        random.Random(13401).shuffle(accepted); path = args.output/(split+'.jsonl')
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for row in accepted: stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        inventory[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(accepted), expected_targets_with_eos=targets,
                                kinds=dict(Counter(r['kind'] for r in accepted)))
        if split != 'train':
            old_eval = parent['evaluation'][split]; assert file_hash(old_eval['file']) == old_eval['sha256']
            chosen = read_json(old_eval['file']) + [dict(r, id=f'{split}:contrast:{i}') for i, r in enumerate(new)]
            path = args.output/f'evaluation-{split}.json'; write_json(path, chosen)
            evaluation[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(chosen))
    design = {**parent['design'], 'revision_reason': 'D natural review shows role inversion, old/new schedule confusion and negation reversal in summaries.',
              'contrast_groups': 'Both polarities and reversed roles stay within one group/split. New given-name pools disjoint; rule/schedule full fact assignment hash split.',
              'limitations': parent['design']['limitations'] + ['New contrasts are authored synthetic cases. Lexical F1 cannot certify negation or role correctness; inspect contrast consistency separately.']}
    write_json(args.output/'manifest.json', {**parent, 'version': 'v5e2-polarity-role-contrasts', 'split': {'files': inventory},
                'evaluation': evaluation, 'design': design, 'parent_manifest_sha256': file_hash(parent_path)})
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
