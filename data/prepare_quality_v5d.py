"""Broader grounded language, copying, number words and calibrated fictional-name QA."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import bucket, item, MISSING
from data.prepare_quality_v5c import NAMES, OBJECTS
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json

WORDS = ['không','một','hai','ba','bốn','năm','sáu','bảy','tám','chín','mười','mười một','mười hai']
UNKNOWN = 'Tôi chưa có thông tin đáng tin cậy về tên này. Bạn có thể cung cấp thêm ngữ cảnh hoặc nguồn tham khảo không?'

CAPITALS = [('Việt Nam','Hà Nội'),('Pháp','Paris'),('Nhật Bản','Tokyo'),('Thái Lan','Bangkok'),
            ('Hàn Quốc','Seoul'),('Đức','Berlin'),('Ý','Roma'),('Anh','London')]
PLANETS = [('Sao Thủy','nhất'),('Sao Kim','hai'),('Trái Đất','ba'),('Sao Hỏa','tư'),
           ('Sao Mộc','năm'),('Sao Thổ','sáu'),('Sao Thiên Vương','bảy'),('Sao Hải Vương','tám')]


def relation_reading(split,count):
    """Common stable facts, mixed relations; factual vocabulary is shared across splits."""
    rng=random.Random(10901+['train','val','test'].index(split));emitted=0;seen=set()
    all_facts=[dict(relation='capital',subject=city,value=country) for country,city in CAPITALS]
    all_facts += [dict(relation='planet',subject=planet,value=rank) for planet,rank in PLANETS]
    while emitted<count:
        facts=sorted(rng.sample(all_facts,rng.randint(2,5)),key=lambda r:r['subject'])
        group=group_for('curated-relations',facts)
        if bucket(group)!=split or group in seen:continue
        seen.add(group);rng.shuffle(facts);target=rng.choice(facts)
        context=' '.join(f'{r["subject"]} là thủ đô của {r["value"]}.' if r['relation']=='capital' else
                         f'{r["subject"]} là hành tinh thứ {r["value"]} tính từ Mặt Trời.' for r in facts)
        inverse=rng.random()<.5
        if target['relation']=='capital':
            question=(f'Thủ đô của {target["value"]} là thành phố nào?' if inverse else f'{target["subject"]} là thủ đô của nước nào?')
            answer=target['subject' if inverse else 'value']
        else:
            question=(f'Hành tinh thứ {target["value"]} tính từ Mặt Trời tên gì?' if inverse else f'{target["subject"]} đứng thứ mấy tính từ Mặt Trời?')
            answer=target['subject'] if inverse else 'thứ '+target['value']
        if split=='val':question='Theo đoạn văn, '+question[0].lower()+question[1:]
        if split=='test':question='Hãy dựa vào thông tin trên: '+question
        yield item(group,'reading',question,answer,context,source='project_curated_relation_reading',facts=facts)
        emitted+=1


def basic_fact_replay(split):
    """Known facts intentionally shared; question wordings, not facts, are held out."""
    for relation, pairs in [('capital',CAPITALS),('planet',PLANETS)]:
        for index,pair in enumerate(pairs):
            if relation=='capital':
                value,subject=pair;wrong=pairs[(index+1)%len(pairs)][0]
                statement=f'{subject} là thủ đô của {value}.'
                forms=[f'{subject} là gì?',f'Hãy giới thiệu thành phố {subject}.',f'Cho tôi biết {subject} là thành phố nào.',f'Nói ngắn gọn về {subject}.']
                truth=f'{subject} là thủ đô của {value}';falsehood=f'{subject} là thủ đô của {wrong}'
                two=f'{subject} là một thành phố. Đây là thủ đô của {value}.'
            else:
                subject,value=pair;wrong=pairs[(index+1)%len(pairs)][1]
                statement=f'{subject} là hành tinh thứ {value} tính từ Mặt Trời.'
                forms=[f'{subject} là gì?',f'Cho biết vị trí của {subject} trong Hệ Mặt Trời.',f'Hãy giới thiệu hành tinh {subject}.',f'Nói ngắn gọn về {subject}.']
                truth=f'{subject} đứng thứ {value} tính từ Mặt Trời';falsehood=f'{subject} đứng thứ {wrong} tính từ Mặt Trời'
                two=f'{subject} là một hành tinh trong Hệ Mặt Trời. Hành tinh này đứng thứ {value} tính từ Mặt Trời.'
            examples=[(q,statement,'definition') for q in (forms[:2] if split=='train' else forms[2:3] if split=='val' else forms[3:])]
            for claim,valid in [(truth,True),(falsehood,False)]:
                q=(f'Có đúng là {claim} không?' if split=='train' else f'{claim}, đúng hay sai?' if split=='val' else f'Thông tin "{claim}" có chính xác không?')
                examples.append((q,('Đúng. ' if valid else 'Không. ')+statement,'true' if valid else 'false'))
            q=(f'Viết đúng hai câu về {subject}.' if split=='train' else f'Giới thiệu {subject} bằng hai câu.' if split=='val' else f'Dùng 2 câu để nói về {subject}.')
            examples.append((q,two,'two_sentences'))
            for repeat in range(30 if split=='train' else 1):
                for q,answer,mode in examples:
                    yield item(f'curated-basic:{relation}:{subject}','known',q,answer,source='project_curated_basic_fact_replay',
                        subject=subject,value=value,relation=relation,mode=mode,repeat=repeat)
    extra=[
        ('moon_light','Không. Mặt Trăng không tự phát sáng; ánh sáng ta nhìn thấy từ Mặt Trăng là ánh sáng Mặt Trời được phản chiếu.',
         ['Mặt Trăng có tự phát sáng không?','Mặt Trăng tự tạo ra ánh sáng phải không?','Ánh sáng Mặt Trăng có phải do chính nó phát ra không?','Mặt Trăng tự sáng hay phản chiếu ánh sáng?']),
        ('plant_two','Cây xanh sử dụng ánh sáng để quang hợp và tạo chất hữu cơ. Quang hợp ở cây xanh giải phóng oxy.',
         ['Viết hai câu về cây xanh.','Giới thiệu cây xanh bằng đúng hai câu.','Hãy dùng 2 câu để nói về cây xanh.','Mô tả cây xanh trong hai câu ngắn.']),
        ('clarify','Bạn có thể gửi nội dung cần giải thích hoặc nói rõ yêu cầu hơn không?',
         ['Tôi muốn bạn giải thích điều này.','Giúp tôi giải thích chuyện đó.','Tôi cần hiểu cái này.','Bạn giải thích nội dung ấy giúp tôi được không?'])]
    for key,answer,forms in extra:
        for repeat in range(60 if split=='train' else 1):
            for q in (forms[:2] if split=='train' else forms[2:3] if split=='val' else forms[3:]):
                yield item('curated-extra:'+key,'conversation' if key=='clarify' else 'known',q,answer,
                    source='project_curated_basic_fact_replay',repeat=repeat)


def group_for(prefix, facts):
    return prefix + ':' + hashlib.sha256(json.dumps(facts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def narratives(split, count):
    rng = random.Random(10301 + ['train','val','test'].index(split))
    emitted = 0; seen = set()
    while emitted < count:
        schema = rng.choice(['actions','travel','prices','rank'])
        names = rng.sample(NAMES, 3)
        if schema == 'actions':
            actions = rng.sample(['mượn sách','trả sách','mua bút','tặng hoa','vẽ tranh','trồng cây'],3)
            days = rng.sample(['thứ Hai','thứ Ba','thứ Tư','thứ Năm','thứ Sáu','thứ Bảy'],3)
            facts = [dict(name=n, action=a, day=d) for n,a,d in zip(names,actions,days)]
            variants = [lambda r:f'{r["name"]} {r["action"]} vào {r["day"]}.',
                        lambda r:f'Vào {r["day"]}, {r["name"]} đã {r["action"]}.',
                        lambda r:f'{r["day"]} là ngày {r["name"]} {r["action"]}.',
                        lambda r:f'{r["name"]} thực hiện việc {r["action"]} hôm {r["day"]}.']
            target=rng.choice(facts); kind=rng.choice(['person','action','day'])
            forms={'person':[f'Ai là người {target["action"]}?',f'Người nào đã {target["action"]}?',f'Hãy cho biết tên người {target["action"]}.'],
                   'action':[f'{target["name"]} đã làm gì?',f'Việc {target["name"]} thực hiện là gì?',f'{target["name"]} làm công việc gì theo đoạn văn?'],
                   'day':[f'{target["name"]} {target["action"]} vào hôm nào?',f'Ngày {target["name"]} {target["action"]} là ngày nào?',f'{target["name"]} thực hiện việc này vào thứ mấy?']}
            answer=target[{'person':'name','action':'action','day':'day'}[kind]]
            question=forms[kind][0 if split=='train' else 1 if split=='val' else 2]
        elif schema == 'travel':
            cities=rng.sample(['Huế','Đà Lạt','Hà Nội','Vinh','Hải Phòng','Cần Thơ','Nha Trang','Đà Nẵng'],3)
            hours=rng.sample(range(6,22),3)
            facts=[dict(city=c,time=str(h)+' giờ') for c,h in zip(cities,hours)]
            variants=[lambda r:f'Chuyến tàu đi {r["city"]} xuất phát lúc {r["time"]}.',
                      lambda r:f'Tàu đến {r["city"]} khởi hành vào {r["time"]}.',
                      lambda r:f'Lúc {r["time"]}, chuyến tàu tới {r["city"]} bắt đầu khởi hành.',
                      lambda r:f'Giờ khởi hành của tàu đi {r["city"]} là {r["time"]}.']
            target=rng.choice(facts); inverse=rng.random()<.4
            question=(f'Tàu nào khởi hành lúc {target["time"]}?' if inverse else f'Chuyến tàu đi {target["city"]} xuất phát lúc nào?')
            if split!='train':question=(f'Điểm đến của tàu khởi hành lúc {target["time"]} là đâu?' if inverse else f'Tàu đến {target["city"]} có giờ khởi hành là mấy giờ?')
            answer=target['city' if inverse else 'time']
        elif schema == 'prices':
            objects=rng.sample(['quyển sách','cây bút','chiếc thước','cuốn vở','hộp màu','túi bánh','cái cốc','chiếc đèn'],3)
            prices=rng.sample(range(2,100),3)
            facts=[dict(object=o,price=f'{p}.000 đồng') for o,p in zip(objects,prices)]
            variants=[lambda r:f'{r["object"].capitalize()} có giá {r["price"]}.',
                      lambda r:f'Giá của {r["object"]} là {r["price"]}.',
                      lambda r:f'Để mua {r["object"]}, cần trả {r["price"]}.',
                      lambda r:f'{r["object"].capitalize()} được bán với giá {r["price"]}.']
            target=rng.choice(facts)
            question=[f'{target["object"].capitalize()} giá bao nhiêu?',f'Cần bao nhiêu tiền để mua {target["object"]}?',f'Hãy nêu giá bán {target["object"]}.'][0 if split=='train' else 1 if split=='val' else 2]
            answer=target['price']
        else:
            ranks=rng.sample(range(1,9),3)
            facts=[dict(name=n,rank=str(r)) for n,r in zip(names,ranks)]
            variants=[lambda r:f'{r["name"]} đứng thứ {r["rank"]} trong bảng xếp hạng.',
                      lambda r:f'{r["name"]} xếp ở vị trí thứ {r["rank"]}.',
                      lambda r:f'Vị trí của {r["name"]} là thứ {r["rank"]}.',
                      lambda r:f'Trong danh sách, {r["name"]} được xếp thứ {r["rank"]}.']
            target=rng.choice(facts);inverse=rng.random()<.5
            question=(f'Ai đứng thứ {target["rank"]}?' if inverse else f'{target["name"]} đứng thứ mấy?')
            if split!='train':question=(f'Tên người ở vị trí thứ {target["rank"]} là gì?' if inverse else f'Vị trí xếp hạng của {target["name"]} là số mấy?')
            answer=target['name' if inverse else 'rank']
        group=group_for('narrative-'+schema,facts)
        if bucket(group)!=split or group in seen:continue
        seen.add(group)
        style=rng.randrange(2) if split=='train' else 2 if split=='val' else 3
        rng.shuffle(facts);context=' '.join(variants[style](r) for r in facts)
        yield item(group,'reading',question,answer,context,schema=schema,source='project_verified_narrative',facts=facts)
        if emitted%4==0:
            # A question whose subject is present but whose requested attribute is absent.
            missing={'actions':f'{names[0]} bao nhiêu tuổi?', 'travel':f'Giá vé chuyến tàu đi {facts[0]["city"]} là bao nhiêu?' if schema=='travel' else '',
                     'prices':f'{facts[0]["object"].capitalize()} được sản xuất ở đâu?' if schema=='prices' else '',
                     'rank':f'{names[0]} đạt bao nhiêu điểm?'}[schema]
            yield item(group,'missing',missing,MISSING,context,schema=schema,source='project_verified_narrative',facts=facts)
        emitted+=1


def word_variants(split, rows):
    rng=random.Random(10401+['train','val','test'].index(split))
    seen=set()
    for row in rows:
        if row['kind']!='arithmetic_word':continue
        a,b=row['operands'];op=row['operation'];name=rng.choice(NAMES)
        noun=rng.choice(['quyển sách','cây bút','quả táo','viên kẹo','bông hoa'])
        av=WORDS[a] if 0<a<len(WORDS) and rng.random()<.5 else str(a)
        bv=WORDS[b] if 0<b<len(WORDS) and rng.random()<.5 else str(b)
        forms={'cộng':[f'{name} có {av} {noun}, được tặng thêm {bv}. Tất cả là bao nhiêu {noun}?',
                       f'Ban đầu có {av} {noun}. Nhận thêm {bv} nữa thì tổng cộng là mấy?',
                       f'Gộp {av} {noun} với {bv} {noun} thì được bao nhiêu?'],
               'trừ':[f'Có {av} {noun}, lấy đi {bv}. Còn lại bao nhiêu {noun}?',
                      f'{name} có {av} {noun} rồi cho bớt {bv}. Hỏi còn bao nhiêu?',
                      f'Ban đầu là {av} {noun}, bớt đi {bv} thì số còn lại bằng bao nhiêu?'],
               'nhân':[f'Mỗi hộp có {av} {noun}. {bv.capitalize()} hộp như thế có tất cả bao nhiêu {noun}?',
                       f'{bv.capitalize()} túi đều đựng {av} {noun} mỗi túi. Cộng lại được mấy {noun}?',
                       f'Có {bv} nhóm. Nếu từng nhóm có {av} {noun}, tổng cộng có bao nhiêu?']}
        q=forms[op][0 if split=='train' else 1 if split=='val' else 2]
        if q in seen:continue
        seen.add(q)
        yield item(row['group'],'arithmetic_word',q,row['response'],operation=op,operands=[a,b],source='project_verified_word_problem_ellipsis')


def fictional_names(split,count):
    rng=random.Random(10501+['train','val','test'].index(split));emitted=0;seen=set()
    while emitted<count:
        name=''.join(rng.choice(['bel','cor','dav','fen','gim','hul','jax','kir','lom','nur','pel','qav','rin','sur','tem','vax','wex','zal']) for _ in range(4)).capitalize()
        group='fictional-company:'+name
        if bucket(group)!=split or group in seen:continue
        seen.add(group)
        product=rng.choice(['giày','bàn ghế','bút chì','đồ chơi','cốc thủy tinh','áo khoác','sách','đèn bàn'])
        question=[f'Bạn biết công ty {name} sản xuất mặt hàng gì không?',f'Công ty {name} làm ra sản phẩm nào?',f'Cho biết sản phẩm do công ty {name} sản xuất.'][0 if split=='train' else 1 if split=='val' else 2]
        yield item(group,'uncertainty',question,UNKNOWN,source='project_fictional_name_calibration',fictional=True)
        context=f'Trong câu chuyện này, công ty {name} chuyên sản xuất {product}.'
        yield item(group,'reading',question,product,context,source='project_fictional_name_calibration',fictional=True)
        emitted+=1


def text_operations(split,count):
    rng=random.Random(10601+['train','val','test'].index(split));emitted=0;seen=set()
    while emitted<count:
        name=rng.choice(NAMES);verb=rng.choice(['đọc','mua','cất','tặng','mượn'])
        obj=rng.choice(['một quyển sách','hai cây bút','ba cuốn vở','một chiếc thước','bốn bưu thiếp'])
        phrase=f'{name} {verb} {obj}'
        if rng.random()<.5:phrase=phrase.lower()
        if rng.random()<.2:phrase=phrase.upper()
        if rng.random()<.3:phrase+=f' giá {rng.randint(1,99)}.000 đồng'
        group='literal:'+phrase
        if bucket(group)!=split or group in seen:continue
        seen.add(group)
        forms=[f'Chỉ chép lại chính xác, giữ nguyên chữ hoa chữ thường: "{phrase}".',
               f'Viết đúng nguyên văn phần trong ngoặc kép: "{phrase}".',
               f'Lấy nguyên văn đoạn được trích dẫn, không thêm gì: "{phrase}".']
        yield item(group,'copy',forms[0 if split=='train' else 1 if split=='val' else 2],phrase,source='project_verified_case_sensitive_copy')
        emitted+=1


def summaries(split,count):
    rng=random.Random(10701+['train','val','test'].index(split));emitted=0;seen=set()
    while emitted<count:
        place=rng.choice(['thư viện','bảo tàng','phòng đọc','nhà triển lãm','cửa hàng sách'])
        start=rng.randint(6,10);end=rng.randint(15,21)
        rule=rng.choice(['giữ yên lặng','xếp hàng khi vào','không mang đồ ăn vào','giữ vệ sinh chung','không hút thuốc'])
        day=rng.choice(['','thứ Hai','thứ Ba','thứ Tư','thứ Năm','thứ Sáu','thứ Bảy','Chủ nhật'])
        facts=dict(place=place,start=start,end=end,rule=rule,day=day)
        group=group_for('summary-opening',facts)
        if bucket(group)!=split or group in seen:continue
        seen.add(group)
        when=f' vào {day}' if day else ''
        requirement=rule if rule.startswith('không ') else 'cần '+rule
        context=f'{place.capitalize()} mở cửa lúc {start} giờ và đóng cửa lúc {end} giờ{when}. Khách đến đây {requirement}.'
        q=['Tóm tắt các ý chính bằng hai câu.', 'Hãy nêu ngắn gọn thời gian mở cửa và yêu cầu đối với khách.', 'Tóm tắt hai thông tin chính trong đoạn.'][0 if split=='train' else 1 if split=='val' else 2]
        answer=f'{place.capitalize()} mở cửa từ {start} giờ đến {end} giờ{when}. Khách {requirement}.'
        yield item(group,'summary',q,answer,context,source='project_verified_grounded_summary',facts=facts)
        emitted+=1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/quality-v5d'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    parent_path=Path('outputs/quality-v5c/manifest.json');parent=read_json(parent_path)
    spec=parent['tokenizer'];tokenizer=load_text_tokenizer(spec['file'])
    inventory={};evaluation={};datasets={};skipped=Counter()
    for split in ('train','val','test'):
        path=parent['split']['files'][split]['file']
        assert file_hash(path)==parent['split']['files'][split]['sha256']
        base=[json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines()]
        rows=list(base)
        rows+=list(narratives(split,12000 if split=='train' else 256))
        rows+=list(word_variants(split,base))
        rows+=list(fictional_names(split,2500 if split=='train' else 128))
        rows+=list(text_operations(split,6000 if split=='train' else 128))
        rows+=list(summaries(split,3000 if split=='train' else 128))
        rows+=list(relation_reading(split,2500 if split=='train' else 128))
        rows+=list(basic_fact_replay(split))
        if split=='train':
            # More exposure to human-translated QA without changing its article split.
            rows.extend(dict(r) for r in base if r['kind']=='real_reading')
        accepted=[];targets=0
        for index,row in enumerate(rows):
            row=dict(row);row['response']=' '+row['response'].lstrip()
            try:encoded=encode_pair(tokenizer,row['prompt'],row['response'],512,spec['special_token_ids'])
            except ValueError as exc:
                if 'exceeds context' not in str(exc):raise
                skipped[split+':'+row['kind']]+=1;continue
            targets+=int((encoded['targets']!=-100).sum())
            accepted.append({**row,'id':f'{split}:{index}','tokens':len(encoded['input_ids'])})
        random.Random(10801).shuffle(accepted);path=args.output/(split+'.jsonl')
        with path.open('w',encoding='utf-8',newline='\n') as f:
            for row in accepted:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        inventory[split]=dict(file=path.as_posix(),sha256=file_hash(path),examples=len(accepted),expected_targets_with_eos=targets,kinds=dict(Counter(r['kind'] for r in accepted)))
        datasets[split]=accepted
        if split!='train':
            groups=defaultdict(list)
            # Stratify new sources to avoid hiding them behind old, easier cases.
            for r in accepted:groups[(r['kind'],r.get('source',''))].append(r)
            chosen=[]
            for (kind,source),group in sorted(groups.items()):
                group.sort(key=lambda r:hashlib.sha256(r['prompt'].encode()).hexdigest())
                chosen.extend(group if kind=='real_reading' else group[:128])
            path=args.output/f'evaluation-{split}.json';write_json(path,chosen)
            evaluation[split]=dict(file=path.as_posix(),sha256=file_hash(path),examples=len(chosen))
    groups={s:{r['group'] for r in rows if r['kind'] not in ('known','conversation','definition_reading')} for s,rows in datasets.items()}
    assert not(groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
    design={**parent['design'],'revision_reason':'C phase1 natural development failures: action roles, prices, number words/ellipsis, case-sensitive copying, summaries and fictional-name hallucination',
        'evaluation_sampling':'Up to128 per kind/source, all human XQuAD. Compare baseline/selected on identical IDs; C scores are a different suite.',
        'limitations':parent['design']['limitations']+['New narratives and summaries are synthetic, not real-user or human-authored benchmark data.', 'Number words cover0..12; broader arithmetic is not established.', 'Fictional-name calibration is a controlled probe, not general factual confidence.', 'Curated capitals/planets are common facts shared across splits; only complete fact combinations are separated, not unseen world knowledge.']}
    write_json(args.output/'manifest.json',{**parent,'version':'v5d-narrative-copy-calibration','split':{'files':inventory},'evaluation':evaluation,'design':design,
        'skipped_full_examples':dict(skipped),'parent_manifest_sha256':file_hash(parent_path)})
    print(json.dumps({'splits':inventory,'skipped':dict(skipped)},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
