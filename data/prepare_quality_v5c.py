"""Variable evidence, inverse questions, word problems and source-aligned answer tokens."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from data.instruction_dataset import encode_pair
from data.prepare_quality_v5 import bucket, item, MISSING
from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json

NAMES = ['An','Bình','Chi','Dũng','Giang','Hà','Hạnh','Hùng','Khang','Lan','Linh','Long','Mai','Nam','Nga','Nhi','Phúc','Quân','Sơn','Trang','Tuấn','Vân','Vy','Yến']
COLORS = ['đỏ','xanh','vàng','tím','trắng','đen','cam','hồng']
OBJECTS = ['sách','bút','thước','kẹo','táo','cam','đồ chơi','bưu thiếp','bút chì','quả bóng']
QUESTIONS = {
    'age': ['{n} bao nhiêu tuổi?', 'Hãy nêu tuổi của {n}.', 'Cho tôi biết số tuổi của {n}.', '{n} hiện mấy tuổi?', 'Tuổi của {n} là bao nhiêu?', 'Người tên {n} có tuổi là bao nhiêu?'],
    'city': ['{n} sống ở đâu?', 'Nơi ở của {n} là thành phố nào?', 'Cho tôi biết nơi sinh sống của {n}.', '{n} đang sống tại đâu?', 'Thành phố nơi {n} sống tên gì?', 'Hãy tìm nơi sinh sống của {n}.'],
    'job': ['{n} làm nghề gì?', 'Công việc của {n} là gì?', 'Cho tôi biết nghề nghiệp của {n}.', '{n} làm công việc nào?', 'Người tên {n} có nghề gì?', 'Hãy tìm nghề của {n}.'],
    'color': ['{n} thích màu gì?', 'Màu yêu thích của {n} là gì?', 'Cho tôi biết màu mà {n} thích.', '{n} ưa màu nào?', 'Màu được {n} yêu thích là màu gì?', 'Hãy tìm màu yêu thích của {n}.'],
    'contents': ['{n} chứa gì?', 'Có gì trong {n}?', 'Đồ vật trong {n} là gì?', 'Cho biết thứ được đặt trong {n}.', 'Bên trong {n} có thứ gì?', 'Hãy tìm đồ vật nằm trong {n}.'],
    'time': ['{n} bắt đầu lúc mấy giờ?', 'Giờ bắt đầu của {n} là mấy giờ?', '{n} bắt đầu vào lúc nào?', 'Cho biết thời gian bắt đầu của {n}.', 'Thời điểm {n} bắt đầu là lúc nào?', 'Hãy tìm giờ bắt đầu của {n}.'],
    'place': ['{n} diễn ra ở đâu?', 'Địa điểm tổ chức {n} là đâu?', '{n} được tổ chức tại đâu?', 'Cho biết nơi diễn ra {n}.', 'Nơi tổ chức {n} là địa điểm nào?', 'Hãy tìm địa điểm của {n}.'],
}


def fact_reading(split, count):
    rng = random.Random({'train': 9101, 'val': 9102, 'test': 9103}[split])
    emitted = 0
    while emitted < count:
        schema = rng.choice(['person','person','box','event'])
        if schema == 'person':
            entities = rng.sample(NAMES, rng.randint(1,4))
            possible = dict(age=[str(n) for n in range(10,81)], city=['Hà Nội','Huế','Đà Nẵng','Hải Phòng','Cần Thơ','Vinh','Đà Lạt','Nha Trang'],
                            job=['giáo viên','kỹ sư','bác sĩ','đầu bếp','thợ may','họa sĩ','nông dân','lập trình viên'],color=COLORS)
        elif schema == 'box':
            entities = ['hộp màu '+c for c in rng.sample(COLORS,rng.randint(2,4))]
            possible = dict(contents=OBJECTS)
        else:
            entities = rng.sample(['cuộc họp','buổi học','buổi tham quan','buổi biểu diễn','hội thảo','buổi tập'],rng.randint(2,4))
            possible = dict(time=[str(n)+' giờ' for n in range(6,22)],place=['thư viện','trường học','nhà văn hóa','công viên','hội trường','sân vận động'])
        facts = {n:{k:rng.choice(possible[k]) for k in rng.sample(list(possible),rng.randint(1,len(possible)))} for n in entities}
        group = 'flex:' + hashlib.sha256(json.dumps(facts,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if bucket(group) != split:
            continue
        sentences = []
        for name, values in facts.items():
            for key,value in values.items():
                formats = dict(age='{n} {v} tuổi.',city='{n} sống ở {v}.',job='{n} làm {v}.',color='{n} thích màu {v}.',
                               contents='{n} chứa {v}.',time='{n} bắt đầu lúc {v}.',place='{n} diễn ra ở {v}.')
                sentence = formats[key].format(n=name,v=value)
                sentences.append(sentence[0].upper()+sentence[1:])
        rng.shuffle(sentences)
        context = ' '.join(sentences)
        name = rng.choice(entities); key = rng.choice(list(facts[name])); value = facts[name][key]
        qi = rng.randrange(4) if split=='train' else 4 if split=='val' else 5
        question = QUESTIONS[key][qi].format(n=name)
        response = value; query = dict(entity=name,attribute=key,inverse=False)
        if schema == 'person' and key in ('city','job','color') and rng.random()<.3 and sum(v.get(key)==value for v in facts.values())==1:
            question = dict(city='Ai sống ở {v}?',job='Ai làm {v}?',color='Ai thích màu {v}?')[key].format(v=value)
            if split=='val':question='Theo đoạn văn, '+question[0].lower()+question[1:]
            if split=='test':question=question[:-1]+' theo thông tin trên?'
            response=name;query['inverse']=True
        suffix = rng.choice(['',' Chỉ trả lời thông tin được hỏi.',' Trả lời ngắn gọn theo đoạn văn.'])
        yield item(group,'reading',question+suffix,response,context,schema=schema,facts=facts,query=query,source='project_synthetic_variable_evidence')
        absent = [(n,k) for n,values in facts.items() for k in possible if k not in values]
        if absent and rng.random()<.7:
            missing_name,missing_key=rng.choice(absent)
        else:
            pool=NAMES if schema=='person' else ['hộp màu '+c for c in COLORS] if schema=='box' else ['buổi hòa nhạc','lễ khai mạc','buổi chiếu phim']
            missing_name=rng.choice([n for n in pool if n not in facts]);missing_key=rng.choice(list(possible))
        question=QUESTIONS[missing_key][qi].format(n=missing_name)
        yield item(group,'missing',question+suffix,MISSING,context,schema=schema,facts=facts,
            query=dict(entity=missing_name,attribute=missing_key,inverse=False),source='project_synthetic_variable_evidence')
        emitted+=1


def word_problems(split,count):
    rng=random.Random({'train':9201,'val':9202,'test':9203}[split]);emitted=0;seen=set()
    while emitted<count:
        op=rng.choice(['cộng','trừ','nhân'])
        a,b=rng.randint(0,50),rng.randint(0,50)
        if op=='nhân':a,b=rng.randint(1,12),rng.randint(1,12)
        if op=='trừ' and a<b:a,b=b,a
        group=f'math:{op}:{min(a,b)}:{max(a,b)}' if op!='trừ' else f'math:{op}:{a}:{b}'
        if bucket(group)!=split:continue
        name=rng.choice(NAMES);noun=rng.choice(['quyển sách','cây bút','quả táo','viên kẹo','bông hoa'])
        variant=rng.randrange(3) if split=='train' else 3 if split=='val' else 4
        forms={
            'cộng': [f'{name} có {a} {noun}, được tặng thêm {b} {noun}. {name} có tất cả bao nhiêu {noun}?',
                     f'Có {a} {noun}. Thêm {b} {noun} nữa thì có tổng cộng bao nhiêu {noun}?',
                     f'{name} mua {a} {noun} buổi sáng và {b} {noun} buổi chiều. Tổng số {noun} đã mua là bao nhiêu?',
                     f'{name} đang có {a} {noun}. Sau khi nhận thêm {b} {noun}, {name} có bao nhiêu {noun}?',
                     f'Hai nhóm lần lượt có {a} và {b} {noun}. Gộp lại thì có mấy {noun}?'],
            'trừ': [f'{name} có {a} {noun}, cho đi {b} {noun}. {name} còn lại bao nhiêu {noun}?',
                    f'Có {a} {noun}. Lấy đi {b} {noun} thì còn lại mấy {noun}?',
                    f'{name} mua {a} {noun} rồi tặng bạn {b} {noun}. Số {noun} còn lại là bao nhiêu?',
                    f'{name} đang giữ {a} {noun}. Sau khi chuyển đi {b} {noun}, còn mấy {noun}?',
                    f'Từ {a} {noun} ban đầu, bớt {b} {noun}. Hãy tính số còn lại.'],
            'nhân': [f'Mỗi hộp có {a} {noun}. {b} hộp có tất cả bao nhiêu {noun}?',
                     f'Có {b} nhóm, mỗi nhóm có {a} {noun}. Tổng số {noun} là bao nhiêu?',
                     f'{name} có {b} túi, mỗi túi đựng {a} {noun}. {name} có tất cả mấy {noun}?',
                     f'{b} hộp giống nhau, mỗi hộp chứa {a} {noun}. Cộng lại có mấy {noun}?',
                     f'{b} nhóm cùng có {a} {noun} mỗi nhóm. Hãy tính số {noun} của tất cả các nhóm.']}
        question=forms[op][variant]
        if question in seen:continue
        seen.add(question)
        answer=a+b if op=='cộng' else a-b if op=='trừ' else a*b
        yield item(group,'arithmetic_word',question,str(answer),operation=op,operands=[a,b],source='project_verified_word_problem')
        emitted+=1


def format_cases(split,count,titles):
    rng=random.Random({'train':9301,'val':9302,'test':9303}[split]);emitted=0
    while emitted<count:
        selected=rng.sample(titles,rng.randint(3,6));index=rng.randrange(len(selected))
        group='format-title:'+hashlib.sha256('|'.join(selected).encode()).hexdigest()
        if bucket(group)!=split:continue
        if emitted%3==0:
            quoted=selected[index]
            forms=[f'Chỉ chép lại phần trong ngoặc kép: "{quoted}".',f'Viết lại chính xác cụm từ "{quoted}".',
                   f'Hãy trả lời bằng đúng nội dung giữa hai dấu ngoặc kép: "{quoted}".',f'Lấy nguyên văn cụm từ được trích: "{quoted}".']
            question=rng.choice(forms[:2]) if split=='train' else forms[2] if split=='val' else forms[3]
            kind='copy'
        else:
            listing=', '.join(selected);ordinal=rng.choice([str(index+1),['nhất','hai','ba','tư','năm','sáu'][index]])
            forms=[f'Trong danh sách {listing}, mục thứ {ordinal} là gì?',f'Lấy phần tử ở vị trí {index+1}: {listing}.',
                   f'Danh sách: {listing}. Chọn mục thứ {ordinal}.',f'Trả lời bằng mục ở vị trí {index+1} trong danh sách {listing}.',
                   f'Hãy lấy mục thứ {ordinal} của danh sách: {listing}.',f'Danh sách gồm {listing}. Mục ở vị trí số {index+1} có tên gì?']
            question=rng.choice(forms[:4]) if split=='train' else forms[4] if split=='val' else forms[5];kind='format'
        yield item(group,kind,question,selected[index],source='project_verified_text_operation')
        emitted+=1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/quality-v5c'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    parent=read_json('outputs/quality-v5b1/manifest.json');spec=parent['tokenizer'];tokenizer=load_text_tokenizer(spec['file'])
    train_records=[json.loads(l) for l in Path(parent['split']['files']['train']['file']).read_text(encoding='utf-8').splitlines()]
    titles=sorted({r['title'] for r in train_records if r['kind']=='known' and 1<=len(r['title'].split())<=4 and all(c not in r['title'] for c in ',;"\n')})
    inventory={};evaluation={};datasets={};skipped=Counter()
    for split in ('train','val','test'):
        rows=train_records if split=='train' else [json.loads(l) for l in Path(parent['split']['files'][split]['file']).read_text(encoding='utf-8').splitlines()]
        if split=='train':
            base=[r for r in rows if r['kind'] not in ('reading','missing')]
            for kind in ('reading','missing'):
                replay=sorted([r for r in rows if r['kind']==kind],key=lambda r:r['id'])[:5000];base.extend(replay)
            base.extend({**r,'group':r['group']+':replay2'} for r in rows if r['kind']=='known')
            base.extend({**r,'group':r['group']+':conversation-repeat'} for r in rows if r['kind']=='conversation')
            rows=base
        rows=rows+list(fact_reading(split,16000 if split=='train' else 128))
        rows+=list(word_problems(split,10000 if split=='train' else 128))
        rows+=list(format_cases(split,10000 if split=='train' else 256,titles))
        accepted=[];targets=0
        for index,row in enumerate(rows):
            row=dict(row);row['response']=' '+row['response'].lstrip()
            if split=='train':
                number=int(hashlib.sha256(row['group'].encode()).hexdigest()[:8],16)
                if number%10<3:
                    prefix=['Tôi muốn hỏi: ','Bạn hãy giúp tôi: ','Cho tôi hỏi, '][number%3]
                    marker='Câu hỏi: ';head,question=row['prompt'].rsplit(marker,1)
                    row['prompt']=head+marker+prefix+question
            try:encoded=encode_pair(tokenizer,row['prompt'],row['response'],512,spec['special_token_ids'])
            except ValueError as exc:
                if 'exceeds context' not in str(exc):raise
                skipped[split+':'+row['kind']]+=1;continue
            targets+=int((encoded['targets']!=-100).sum())
            accepted.append({**row,'id':f'{split}:{index}','tokens':len(encoded['input_ids'])})
        random.Random(9401).shuffle(accepted);file=args.output/(split+'.jsonl')
        with file.open('w',encoding='utf-8',newline='\n') as stream:
            for row in accepted:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        inventory[split]=dict(file=file.as_posix(),sha256=file_hash(file),examples=len(accepted),expected_targets_with_eos=targets,kinds=dict(Counter(r['kind'] for r in accepted)))
        datasets[split]=accepted
        if split!='train':
            groups=defaultdict(list)
            for row in accepted:groups[row['kind']].append(row)
            chosen=[]
            for kind,group in sorted(groups.items()):
                group.sort(key=lambda r:hashlib.sha256(r['prompt'].encode()).hexdigest())
                chosen.extend(group if kind=='real_reading' else group[:128])
            file=args.output/f'evaluation-{split}.json';write_json(file,chosen)
            evaluation[split]=dict(file=file.as_posix(),sha256=file_hash(file),examples=len(chosen))
    groups={s:{r['group'] for r in rows if r['kind'] not in ('known','conversation','definition_reading')} for s,rows in datasets.items()}
    assert not(groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
    design={**parent['design'],'revision_reason':'Natural diagnostics expose absent attributes, inverse queries, word problems and non-space answer segmentation',
        'answer_prefix':'One leading space aligns first answer subwords with words inside source passages; no retrieval or output repair',
        'synthetic_split':'New flexible facts/list cases grouped by full fact assignment or list; vocabulary may be shared. Math operand grouping preserved across all rounds.',
        'gates':{**parent['design']['gates'],'arithmetic_word_exact_match':.90,'copy_exact_match':.95},
        'selection':'Mean of synthetic skill EM (including word arithmetic/copy) and F1 for natural/translated QA, conversation and legacy regressions; inspect every component'}
    write_json(args.output/'manifest.json',{**parent,'version':'v5c-variable-evidence-spaced-answers','split':{'files':inventory},'evaluation':evaluation,
        'design':design,'skipped_full_examples':dict(skipped),'parent_manifest_sha256':file_hash('outputs/quality-v5b1/manifest.json')})
    print(json.dumps({'splits':inventory,'skipped':dict(skipped)},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
