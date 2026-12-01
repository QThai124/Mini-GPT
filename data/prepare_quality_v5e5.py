"""Unicode copying beyond fixed phrases, with training-only malformed QA quarantine."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import unicodedata

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import bucket, item
from data.qa_quality import quarantine_empty_qa_answers
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


WORDS = ('bình minh hoàng hôn mây gió nắng mưa sương tuyết xuân hạ thu đông '
         'biển núi sông hồ cánh đồng chiếc lá bông hoa tiếng chim đường phố '
         'màu đỏ tím xanh trắng vàng đen hồng cam quyển vở bút thước giấy '
         'yên tĩnh sáng tối nhẹ nhàng trong trẻo dịu dàng ánh đèn căn phòng '
         'bàn ghế cửa kính quả táo lê xoài chuối cà phê nước trà sách').split()
LETTERS = 'aăâbcdđeêghiklmnoôơpqrstuưvxyáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ'


def unicode_copy_rows(split, count):
    rng = random.Random(17101 + ['train', 'val', 'test'].index(split))
    seen = set()
    while len(seen) < count:
        if rng.random() < .3:
            base = ''.join(rng.choice(LETTERS) for _ in range(rng.randint(3, 15)))
            source_type = 'arbitrary_characters'
        else:
            base = ' '.join(rng.choices(WORDS, k=rng.randint(2, 6)))
            source_type = 'word_combinations'
        if rng.random() < .15:
            base += f'-{rng.randrange(1000):03d}'
        # Case and canonical Unicode variants share one group and split.
        group = 'unicode-literal:' + unicodedata.normalize('NFC', base).casefold()
        if group in seen or bucket(group) != split: continue
        seen.add(group)
        case = rng.choice(['lower', 'upper', 'mixed', 'mixed'])
        phrase = base.upper() if case == 'upper' else ''.join(c.upper() if rng.random() < .5 else c for c in base) if case == 'mixed' else base
        # The frozen tokenizer normalizes to NFC. Do not create impossible
        # codepoint-exact NFD targets or silently claim NFD copying support.
        normalization = 'NFC'
        phrase = unicodedata.normalize(normalization, phrase)
        forms = [f'Chép chính xác: "{phrase}".', f'Viết lại nguyên chuỗi "{phrase}".',
                 f'Giữ nguyên mọi chữ hoa, chữ thường và dấu: "{phrase}".',
                 f'Chỉ trả lời bằng nội dung trong dấu ngoặc kép: "{phrase}".',
                 f'Sao chép từng ký tự, không sửa: "{phrase}".',
                 f'Trả lại đúng văn bản được trích: "{phrase}".',
                 f'Hãy chép lại đoạn trích sau y nguyên: "{phrase}".',
                 f'Ghi đúng chuỗi ký tự giữa hai dấu ngoặc kép: "{phrase}".']
        qi = rng.randrange(6) if split == 'train' else 6 if split == 'val' else 7
        yield item(group, 'copy', forms[qi], phrase, source='project_unicode_literal_copy',
                   copy_case=case, unicode_normalization=normalization, literal_type=source_type,
                   question_form=qi, normalization_policy='NFC input only; frozen tokenizer does not preserve NFD codepoints.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/quality-v5e5'))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    parent_path = Path('outputs/quality-v5e4/manifest.json'); parent = read_json(parent_path)
    spec = parent['tokenizer']; tokenizer = load_text_tokenizer(spec['file'], expected_sha256=spec['sha256'])
    inventory, evaluation = {}, {}
    for split in ('train', 'val', 'test'):
        old = parent['split']['files'][split]; assert file_hash(old['file']) == old['sha256']
        rows = [json.loads(line) for line in Path(old['file']).read_text(encoding='utf-8').splitlines()]
        if split == 'train':
            rows, quarantine = quarantine_empty_qa_answers(rows)
            write_json(args.output/'training-quarantine.json', dict(parent_sha256=old['sha256'],
                removed=len(quarantine), records=quarantine,
                scope='Training only; evaluation labels and existing cases unchanged. Does not detect all semantic translation errors.'))
        new = list(unicode_copy_rows(split, 24000 if split == 'train' else 256))
        accepted, targets = [], 0
        for i, row in enumerate(rows + new):
            row = dict(row, response=' ' + row['response'].lstrip())
            encoded = encode_pair(tokenizer, row['prompt'], row['response'], 512, spec['special_token_ids'])
            targets += int((encoded['targets'] != -100).sum())
            accepted.append(dict(row, id=f'{split}:{i}', tokens=len(encoded['input_ids'])))
        random.Random(17201).shuffle(accepted); path = args.output/(split+'.jsonl')
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for row in accepted: stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        inventory[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(accepted),
            expected_targets_with_eos=targets, kinds=dict(Counter(r['kind'] for r in accepted)))
        if split != 'train':
            old_eval = parent['evaluation'][split]; assert file_hash(old_eval['file']) == old_eval['sha256']
            chosen = read_json(old_eval['file']) + [dict(r, id=f'{split}:unicode:{i}') for i, r in enumerate(new)]
            path = args.output/f'evaluation-{split}.json'; write_json(path, chosen)
            evaluation[split] = dict(file=path.as_posix(), sha256=file_hash(path), examples=len(chosen))
    design = {**parent['design'],
        'revision_reason': 'E3 copies arbitrary ASCII codes but still changes Vietnamese case/accents; observed malformed MT QA targets quarantined from training.',
        'unicode_split': 'Whole NFC-casefold literal determines split; shared characters/words, distinct combinations. NFC inputs only, matching the frozen tokenizer.',
        'limitations': parent['design']['limitations'] + [
            'Unicode-copy tasks are synthetic. They do not establish factual or general language quality.',
            'The existing tokenizer normalizes text to NFC; exact preservation of decomposed NFD codepoints is unsupported.',
            'Only punctuation-only QA labels are quarantined; other translation errors remain.']}
    write_json(args.output/'manifest.json', {**parent, 'version': 'v5e5-unicode-copy-qa-quarantine',
        'split': {'files': inventory}, 'evaluation': evaluation, 'design': design,
        'additional_training_quarantine': {'file': (args.output/'training-quarantine.json').as_posix(),
            'sha256': file_hash(args.output/'training-quarantine.json'), 'examples': len(quarantine)},
        'parent_manifest_sha256': file_hash(parent_path)})
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
