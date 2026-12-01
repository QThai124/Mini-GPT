"""Native prose and reviewed synthetic stories; hold out entire literary works."""
from pathlib import Path
from collections import Counter
import hashlib,json,re,shutil,unicodedata
from data.continuation_quality import normalized
from data.prepare_continuation_pilot import digest,file_hash
from data.vi_tokenizer import load_text_tokenizer,encode_document

OUT=Path('outputs/continuation-prose-v2b')
VAL_WORKS={'Dưới bóng hoàng lan','Gió lạnh đầu mùa'}
TEST_WORKS={'Hai đứa trẻ','Cô hàng xén'}


def chunks(text):
    paragraphs=[p.strip() for p in re.split(r'\n\s*\n|\n',text) if p.strip()]
    pieces=[];current=[];length=0
    for p in paragraphs:
        if length+len(p)>1200 and current:
            pieces.append('\n'.join(current));current=[];length=0
        current.append(p);length+=len(p)
    if current:pieces.append('\n'.join(current))
    return [p for p in pieces if 180<=len(p)<=4500 and '\ufffd' not in p]


def spans(text):
    w=normalized(text).split()
    for i in range(max(0,len(w)-31)):
        yield hashlib.blake2b(' '.join(w[i:i+32]).encode(),digest_size=12).digest()


def main():
    OUT.mkdir(exist_ok=False);(OUT/'splits').mkdir();(OUT/'tokenizer').mkdir()
    literary=[json.loads(s) for s in Path('runs/continuation-recovery-20261129/wikisource/prose.jsonl').read_text(encoding='utf-8').splitlines()]
    literary += [json.loads(s) for s in Path('runs/continuation-recovery-20261129/wikisource-bulk/prose-corrected.jsonl').read_text(encoding='utf-8').splitlines()]
    literary=list({r['id']:r for r in literary}.values())
    parents={r['work'] for r in literary if r['title'].startswith(r['work']+'/')}
    literary=[r for r in literary if r['title'] not in parents]
    assert VAL_WORKS|TEST_WORKS <= {r['work'] for r in literary},'Missing held-out works'
    source_splits={'train':[],'val':[],'test':[]}
    for r in literary:
        split='val' if r['work'] in VAL_WORKS else 'test' if r['work'] in TEST_WORKS else 'train'
        for i,t in enumerate(chunks(r['text'])):
            t=unicodedata.normalize('NFC',t).replace('\xad','').replace('Ð','Đ')
            source_splits[split].append({**r,'id':f"literary-{r['id']}-{i}",'text':t,'source':'vi.wikisource.org','group_id':r['work']})
    # All of this distinct small source is training-only, avoiding near-template
    # cross-split leakage from its repeated themes and character names.
    for i,line in enumerate(Path('runs/continuation-recovery-20261129/alternative/vietnamese.jsonl').read_text(encoding='utf-8').splitlines()):
        r=json.loads(line)
        for j,t in enumerate(chunks(unicodedata.normalize('NFC',r['output']))):
            source_splits['train'].append(dict(id=f'synthetic-{i}-{j}',text=t,source='Dxniz/TinyStories-Multilingual',group_id=f'synthetic-{i}'))
    protected=set()
    for split in ['val','test']:
        for r in source_splits[split]:protected.update(spans(r['text']))
    for path in ['outputs/v3-expanded/splits/val.jsonl','outputs/v3-expanded/splits/test.jsonl',
                 'dist/Mini-GPT-Nhom14-DeTai09-20261129-r5/outputs/v2-grouped/splits/val.jsonl',
                 'dist/Mini-GPT-Nhom14-DeTai09-20261129-r5/outputs/v2-grouped/splits/test.jsonl']:
        for line in Path(path).read_text(encoding='utf-8').splitlines():protected.update(spans(json.loads(line)['text']))
    eval_spec=json.loads(Path('configs/continuation_eval.json').read_text(encoding='utf-8'))
    eval_prefixes=[normalized(r['prompt']) for part in ['development','acceptance'] for r in eval_spec[part] if len(normalized(r['prompt']).split())>=6]
    rejected=[];seen=set();train=[]
    for r in source_splits['train']:
        n=normalized(r['text']);key=digest(n)
        if key in seen:why='exact_duplicate'
        elif any(s in protected for s in spans(r['text'])):why='protected_32word_span'
        elif any(p in n for p in eval_prefixes):why='evaluation_prefix'
        else:why=None
        if why:rejected.append({'id':r['id'],'reason':why});continue
        seen.add(key)
        if int(digest(r['id'])[:2],16)%2==0:r={**r,'text':r['text'][0].lower()+r['text'][1:]}
        train.append(r)
    tok_source=Path('dist/Mini-GPT-Nhom14-DeTai09-20261129-r5/artifacts/models/gpt-quality-v3/tokenizer.json')
    tok_path=OUT/'tokenizer/tokenizer.json';shutil.copyfile(tok_source,tok_path);tokenizer=load_text_tokenizer(tok_path);special={'<bos>':0,'<eos>':1,'<pad>':2}
    def targets(r):return len(encode_document(tokenizer,r['text'],special))-1
    prose_targets=sum(targets(r) for r in train)
    wiki=[json.loads(s) for s in Path('outputs/v3-expanded/splits/train.jsonl').read_text(encoding='utf-8').splitlines()]
    wiki.sort(key=lambda r:digest('wiki-replay-1911:'+r['id']))
    replay=[];tokens=0
    for r in wiki:
        if tokens>=prose_targets/4:break
        if any(s in protected for s in spans(r['text'])):continue
        replay.append({**r,'source':'v3-wikipedia-train','group_id':'wiki-'+r['id']});tokens+=targets(r)
    mixed=train+replay;mixed.sort(key=lambda r:digest('mixed-order:'+r['id']))
    inventory={}
    datasets={'train':mixed,'val':source_splits['val'],'test':source_splits['test'],'control':wiki,
              'wiki_val':[json.loads(s) for s in Path('outputs/v3-expanded/splits/val.jsonl').read_text(encoding='utf-8').splitlines()]}
    for name,rows in datasets.items():
        dest=OUT/f'splits/{name}.jsonl'
        with dest.open('x',encoding='utf-8',newline='\n') as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        inventory[name]=dict(file=dest.as_posix(),sha256=file_hash(dest),articles=len(rows),expected_targets_with_eos=sum(targets(r) for r in rows))
    manifest=dict(version='continuation-prose-v2',source={'notice':'source-notices.json'},
        tokenizer=dict(file=tok_path.as_posix(),sha256=file_hash(tok_path),vocab_size=8192,special_token_ids=special),
        batch_contract=dict(context_length=256,target_ignore_index=-100,padding_side='right'),split={'files':inventory},
        design={'validation_works':sorted(VAL_WORKS),'test_works':sorted(TEST_WORKS),'synthetic_source':'Training-only, not used as held-out evidence.',
                'filter':'Exact train duplicates, protected normalized 32-word spans and long evaluation prefixes excluded.',
                'normalization':'NFC; remove soft hyphen; legacy capital eth to Vietnamese Đ; half of train chunk initials lowercased.',
                'limitations':['Historical prose has old vocabulary and occasional transcription errors.','Synthetic stories have narrow themes and invented names.','No semantic paraphrase decontamination claim.']})
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    control=json.loads(json.dumps(manifest));control['version']='continuation-prose-v2-control';control['split']['files']['train']=inventory['control']
    (OUT/'control-manifest.json').write_text(json.dumps(control,ensure_ascii=False,indent=2),encoding='utf-8')
    audit=dict(works=len({r['work'] for r in literary}),literary_pages=len(literary),source_counts=dict(Counter(r['source'] for r in train)),
        prose_targets=prose_targets,wiki_replay_targets=tokens,rejected=rejected,protected_32word_hashes=len(protected),
        raw_prose_sha256=file_hash('runs/continuation-recovery-20261129/wikisource/prose.jsonl'),eval_spec_sha256=file_hash('configs/continuation_eval.json'),
        raw_bulk_prose_sha256=file_hash('runs/continuation-recovery-20261129/wikisource-bulk/prose-corrected.jsonl'),
        old_translated_dataset_used=False)
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copyfile('runs/continuation-recovery-20261129/wikisource/source.json',OUT/'wikisource-notice.json')
    shutil.copyfile('runs/continuation-recovery-20261129/wikisource-bulk/source.json',OUT/'wikisource-bulk-notice.json')
    shutil.copyfile('runs/continuation-recovery-20261129/alternative/README.md',OUT/'synthetic-source-README.md')
    notices=dict(native=dict(attribution='Thạch Lam, Nam Cao, Ngô Tất Tố, Vũ Trọng Phụng; Wikisource contributors',revision_urls='Per literary row',notice=['wikisource-notice.json','wikisource-bulk-notice.json']),
                 synthetic=dict(repository='Dxniz/TinyStories-Multilingual',revision='51c98d89398e26e680551d38102a5cae59388648',license='apache-2.0'),
                 wiki=dict(attribution='Vietnamese Wikipedia contributors',license='cc-by-sa-3.0/gfdl',revision='859a94672c6c0a0cfd1c19c5506d02e0e4604cda'))
    (OUT/'source-notices.json').write_text(json.dumps(notices,ensure_ascii=False,indent=2),encoding='utf-8')
    sample=[]
    for source in ['vi.wikisource.org','Dxniz/TinyStories-Multilingual']:
        sample+=sorted([r for r in train if r['source']==source],key=lambda r:digest('review-v2:'+r['id']))[:12]
    (OUT/'training-reading-sample.json').write_text(json.dumps(sample,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k!='rejected'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
