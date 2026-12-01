"""Compositional policy questions and varied active/passive transfer evidence.

Synthetic development data: exact scenario assignments and their counterfactuals
stay together. No text is copied from the project's natural diagnostic prompts.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import bucket, item
from data.prepare_quality_v5e import people
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


LOCATIONS = ['phòng thực hành', 'phòng trưng bày', 'khu đọc sách', 'sân thể thao',
             'khu cắm trại', 'phòng máy tính', 'khu sinh hoạt', 'nhà thi đấu']
ACTIVITIES = ['dùng máy ảnh', 'ăn uống', 'bật nhạc', 'sử dụng máy tính', 'đi giày vào',
              'mang túi xách vào', 'gọi điện', 'đem thú nuôi vào']
OBJECTS = ['chiếc ô', 'quyển truyện', 'hộp màu', 'tấm bản đồ', 'túi hạt giống',
           'cuốn sổ', 'chiếc đèn pin', 'bức tranh', 'chiếc khăn', 'tập tài liệu']


def key(prefix, value):
    return prefix+':'+hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def form_index(split, rng):
    return rng.randrange(4) if split=='train' else 4 if split=='val' else 5


def policy_composition(split, count):
    rng=random.Random(23101+['train','val','test'].index(split));seen=set()
    while len(seen)<count:
        a,b=rng.sample(LOCATIONS,2);action=rng.choice(ACTIVITIES)
        start,end=rng.randint(6,11),rng.randint(15,22)
        group=key('e8-policy',dict(places=sorted((a,b)),action=action,start=start,end=end))
        if group in seen or bucket(group)!=split:continue
        seen.add(group)
        qi=form_index(split,rng);style=rng.randrange(4)
        for reverse in (False,True):
            permitted,forbidden=(b,a) if reverse else (a,b)
            clauses=[
                [f'{permitted.capitalize()} cho phép khách {action}.',f'{forbidden.capitalize()} cấm khách {action}.'],
                [f'Tại {permitted}, khách được {action}.',f'Tại {forbidden}, khách không được {action}.'],
                [f'Việc {action} được phép ở {permitted}.',f'Việc {action} bị cấm ở {forbidden}.'],
                [f'Nội quy của {permitted} không cấm việc {action}.',f'Nội quy của {forbidden} không cho phép việc {action}.'],
            ][style]
            if len(seen)%2:clauses.reverse()
            context=' '.join(clauses)+f' Cả hai nơi mở từ {start} giờ đến {end} giờ.'
            facts=dict(permitted=permitted,forbidden=forbidden,action=action,start=start,end=end)
            meta=dict(source='project_compositional_policy_e8',facts=facts,question_form=qi,context_form=style,reverse=reverse)
            for place in (a,b):
                allowed=place==permitted
                direct=[f'Khách có thể {action} ở {place} không?',f'Ở {place}, {action} có được phép không?',
                    f'Nội quy của {place} có cho {action} không?',f'Khách {action} tại {place} có đúng quy định không?',
                    f'Tại địa điểm {place}, khách thực hiện việc {action} thì có được chấp nhận không?',
                    f'Quy định tại {place} có đồng ý cho khách {action} không?'][qi]
                violation=[f'Khách {action} tại {place} có vi phạm quy định không?',f'{action.capitalize()} ở {place} có trái nội quy không?',
                    f'Việc {action} tại {place} có bị cấm không?',f'Khách sẽ làm sai quy định nếu {action} ở {place}, đúng không?',
                    f'Tại địa điểm {place}, việc khách {action} có làm trái quy định không?',
                    f'Nếu khách {action} trong {place}, đó có phải hành vi vi phạm không?'][qi]
                for mode,question,truth in [('allowed',direct,allowed),('violation',violation,not allowed)]:
                    yield item(group,'reading',question,'Có.' if truth else 'Không.',context,
                               **meta,mode=mode,queried_place=place,boolean_answer=truth)
            for mode,answer in [('permitted',permitted),('forbidden',forbidden)]:
                relation='cho phép' if mode=='permitted' else 'cấm'
                question=[f'Nơi nào {relation} việc {action}?',f'Tìm địa điểm {relation} khách {action}.',
                    f'Chỗ nào có quy định {relation} việc {action}?',f'Hãy nêu nơi {relation} khách {action}.',
                    f'Theo hai nội quy, địa điểm nào {relation} việc {action}?',
                    f'Trong hai nơi được nhắc đến, nơi {relation} khách {action} là nơi nào?'][qi]
                yield item(group,'reading',question,answer,context,**meta,mode=mode)


def transfer_composition(split,count):
    rng=random.Random(23201+['train','val','test'].index(split));seen=set()
    while len(seen)<count:
        a,b,c=people(split,rng,3)
        obj,other=rng.sample(OBJECTS,2)
        group=key('e8-transfer',dict(people=sorted((a,b,c)),objects=sorted((obj,other))))
        if group in seen:continue
        seen.add(group)
        qi=form_index(split,rng);style=rng.randrange(8);distractor=rng.randrange(3)
        for reverse in (False,True):
            giver,recipient=(b,a) if reverse else (a,b)
            contexts=[f'{giver} đưa {obj} cho {recipient}.',
                f'{recipient} nhận {obj} từ {giver}.',
                f'{recipient} được {giver} tặng {obj}.',
                f'{obj.capitalize()} được {giver} trao cho {recipient}.',
                f'Người đưa {obj} là {giver}; người nhận là {recipient}.',
                f'{giver} chuyển {obj} đến tay {recipient}.',
                f'Ban đầu {giver} giữ {obj}. Sau đó {giver} giao {obj} cho {recipient}.',
                f'{giver} không tặng {obj} cho {c} mà tặng cho {recipient}.']
            extras=[f'{c} giữ {other} và chứng kiến việc đó.',f'Còn {other} do {c} giữ.',
                    f'{c} không tham gia trao nhận {obj}; {c} chỉ giữ {other}.']
            context=(contexts[style]+' '+extras[distractor] if len(seen)%2 else extras[distractor]+' '+contexts[style])
            giver_q=[f'Ai đã trao {obj}?',f'{obj.capitalize()} do ai đưa?',f'Người giao {obj} là ai?',
                f'Ai là người tặng hoặc đưa {obj} trong đoạn?',f'Tên người chuyển {obj} cho người kia là gì?',
                f'Người thực hiện việc trao {obj} tên gì?'][qi]
            receiver_q=[f'Ai nhận {obj}?',f'{obj.capitalize()} được đưa cho ai?',f'Sau việc trao đồ, ai giữ {obj}?',
                f'Người được trao {obj} là ai?',f'{obj.capitalize()} đến tay người nào sau khi được chuyển?',
                f'Tên người tiếp nhận {obj} là gì?'][qi]
            observer_q=[f'Ai đang giữ {other}?',f'{other.capitalize()} do ai giữ?',f'Người có {other} tên gì?',
                f'Trong đoạn, ai giữ {other}?',f'Đồ vật {other} hiện do người nào giữ?',
                f'Hãy tìm tên người đang cầm giữ {other}.'][qi]
            facts=dict(giver=giver,recipient=recipient,observer=c,object=obj,other_object=other)
            for mode,question,answer in [('giver',giver_q,giver),('recipient',receiver_q,recipient),('observer',observer_q,c)]:
                yield item(group,'reading',question,answer,context,source='project_compositional_transfer_e8',
                    facts=facts,mode=mode,question_form=qi,context_form=style,entity_pool=split,reverse=reverse)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/quality-v5e8'))
    parser.add_argument('--groups',type=int,default=4000)
    args=parser.parse_args()
    if args.groups<1:raise ValueError('groups must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    parent_path=Path('outputs/quality-v5e6/manifest.json');parent=read_json(parent_path)
    spec=parent['tokenizer'];tokenizer=load_text_tokenizer(spec['file'],expected_sha256=spec['sha256'])
    inventory,evaluation={},{}
    for split in ('train','val','test'):
        old=parent['split']['files'][split];assert file_hash(old['file'])==old['sha256']
        rows=[json.loads(line) for line in Path(old['file']).read_text(encoding='utf-8').splitlines()]
        count=args.groups if split=='train' else 64
        new=[*policy_composition(split,count),*transfer_composition(split,count)]
        accepted=[];targets=0
        for i,row in enumerate(rows+new):
            row=dict(row,response=' '+row['response'].lstrip())
            encoded=encode_pair(tokenizer,row['prompt'],row['response'],512,spec['special_token_ids'])
            targets+=int((encoded['targets']!=-100).sum())
            accepted.append(dict(row,id=f'{split}:{i}',tokens=len(encoded['input_ids'])))
        random.Random(23301).shuffle(accepted);path=args.output/(split+'.jsonl')
        with path.open('x',encoding='utf-8',newline='\n') as f:
            for row in accepted:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        inventory[split]=dict(file=path.as_posix(),sha256=file_hash(path),examples=len(accepted),
            expected_targets_with_eos=targets,kinds=dict(Counter(r['kind'] for r in accepted)))
        if split!='train':
            old_eval=parent['evaluation'][split];assert file_hash(old_eval['file'])==old_eval['sha256']
            cases=read_json(old_eval['file'])+[dict(r,id=f'{split}:composition:{i}') for i,r in enumerate(new)]
            path=args.output/f'evaluation-{split}.json';write_json(path,cases)
            evaluation[split]=dict(file=path.as_posix(),sha256=file_hash(path),examples=len(cases))
    design={**parent['design'],'revision_reason':'Existing development cases expose polarity-query inversion and active/passive role confusion despite simpler synthetic gates.',
        'composition':'Two locations with opposite permissions; both allowed and violation questions per location and inverse lookup. Eight transfer voices with object-specific distractors, role reversal and observer questions.',
        'split_policy':'Whole unordered policy fact assignments hash-split; transfers use existing disjoint personal name pools. Every counterfactual stays in one group. Question wording0..3train,4val,5test; semantic modes occur in all splits.',
        'limitations':parent['design']['limitations']+['Procedural synthetic data with shared grammar/vocabulary; passing its heldout templates is not broad natural-language understanding.','Natural diagnostic failures informed task selection; those diagnostics are development, never a blind test.']}
    write_json(args.output/'manifest.json',{**parent,'version':'v5e8-compositional-policy-transfer','split':{'files':inventory},
        'evaluation':evaluation,'design':design,'parent_manifest_sha256':file_hash(parent_path)})
    print(json.dumps(inventory,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
