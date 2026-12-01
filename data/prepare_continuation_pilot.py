"""Build grouped narrative/wiki pilot data, preserving source and all rejections."""
import argparse
from collections import Counter
import hashlib,json,re,shutil
from pathlib import Path
import unicodedata

from data.continuation_quality import normalized,narrative_segments
from data.vi_tokenizer import load_text_tokenizer,encode_document


def digest(text): return hashlib.sha256(text.encode()).hexdigest()
def file_hash(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def strict_rejection(row):
    text=row['vi']
    if re.search(r'\banh\b',text,re.I): return 'unstable_child_pronoun'
    if re.search(r'\b(dog|cat|bird|duck|rabbit|bear|fox|fairy|magic|dragon|monster|princess|king|prince)\b',row['en'],re.I): return 'outside_realistic_pilot'
    if any(line.strip() and line.strip()[-1] not in '.!?"”’' for line in text.splitlines()): return 'unfinished_paragraph'
    if re.search(r'[.!?][A-ZÀ-Ỹ]',text):return 'missing_sentence_space'
    if len(text)>1600:return 'long_translation'
    return None


def grouped_split(rows):
    """Union exact source/text and shared normalized long paragraphs before split.

    Does not claim semantic deduplication; every retained source has one group.
    """
    parents=list(range(len(rows)));owners={}
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,r in enumerate(rows):
        keys=['source:'+r['source_id'],'text:'+digest(normalized(r['text']))]
        for p in r['text'].splitlines():
            n=normalized(p)
            if len(n)>=120:keys.append('paragraph:'+digest(n))
        # Long overlapping spans also join stories whose paragraph layout differs.
        ws=normalized(r['text']).split()
        keys += ['span:'+digest(' '.join(ws[j:j+32])) for j in range(max(0,len(ws)-31))]
        for key in keys:
            if key in owners:parents[find(i)]=find(owners[key])
            else:owners[key]=i
    groups={}
    for i,r in enumerate(rows):groups.setdefault(find(i),[]).append(r)
    result={'train':[],'val':[],'test':[]}
    for group in groups.values():
        gid=min(r['source_id'] for r in group)
        bucket=int(digest('continuation-split-1911:'+gid)[:8],16)%100
        split='val' if bucket<5 else 'test' if bucket<10 else 'train'
        for r in group:result[split].append({**r,'group_id':gid})
    return result,len(groups)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('outputs/continuation-pilot-v1'))
    a=p.parse_args();a.output.mkdir(exist_ok=False);(a.output/'splits').mkdir();(a.output/'tokenizer').mkdir()
    counts=Counter();rows=[];seen=set();rejected=[]
    for line in Path('runs/continuation-recovery-20261129/screen/candidates.jsonl').read_text(encoding='utf-8').splitlines():
        r=json.loads(line);why=strict_rejection(r)
        if r['id'] in seen:why='duplicate_english'
        if why:counts[why]+=1;rejected.append({'source_index':r['source_index'],'reason':why});continue
        seen.add(r['id']);rows.append(dict(id='translated-'+r['id'],source_id=r['id'],text=unicodedata.normalize('NFC',r['vi']),
            source='nampdn-ai/tinystories-vietnamese',source_index=r['source_index']))
    for i,line in enumerate(Path('runs/continuation-recovery-20261129/alternative/vietnamese.jsonl').read_text(encoding='utf-8').splitlines()):
        r=json.loads(line);t=unicodedata.normalize('NFC',r['output']).strip();sid=digest(normalized(t))
        if not 350<=len(t)<=5000 or '\ufffd' in t:counts['alternative_surface']+=1;continue
        rows.append(dict(id='original-'+sid,source_id=sid,text=t,source='Dxniz/TinyStories-Multilingual',source_index=i))
    # Rank once before grouping; exact translated-text duplicates removed globally.
    rows.sort(key=lambda r:digest('row-order:'+r['id']));unique={}
    for r in rows:unique.setdefault(digest(normalized(r['text'])),r)
    rows=list(unique.values());splits,groups=grouped_split(rows)
    tokenizer_source=Path('dist/Mini-GPT-Nhom14-DeTai09-20261129-r5/artifacts/models/gpt-quality-v3/tokenizer.json')
    tokenizer_path=a.output/'tokenizer/tokenizer.json';shutil.copyfile(tokenizer_source,tokenizer_path)
    tokenizer=load_text_tokenizer(tokenizer_path);special={'<bos>':0,'<eos>':1,'<pad>':2}
    train=[]
    for r in splits['train']:
        for j,text in enumerate(narrative_segments(r['text'])):
            # Case variant remains in the same source split. One variant per segment.
            if int(digest(r['id']+str(j))[:2],16)%2==0:text=text[0].lower()+text[1:]
            train.append({**r,'id':r['id']+f'-segment-{j}','text':text,'segment':j})
    def target_count(row):return len(encode_document(tokenizer,row['text'],special))-1
    narrative_tokens=sum(target_count(r) for r in train)
    wiki=[json.loads(s) for s in Path('outputs/v3-expanded/splits/train.jsonl').read_text(encoding='utf-8').splitlines()]
    wiki.sort(key=lambda r:digest('wiki-replay-1911:'+r['id']))
    replay=[];replay_tokens=0
    for r in wiki:
        if replay_tokens>=narrative_tokens/4:break
        replay.append({**r,'source':'v3-wikipedia-train','group_id':'wiki-'+r['id']});replay_tokens+=target_count(r)
    mixed=train+replay;mixed.sort(key=lambda r:digest('mixed-order:'+r['id']))
    inventory={}
    all_sets={'train':mixed,'val':splits['val'],'test':splits['test'],'control':wiki,'wiki_val':[json.loads(s) for s in Path('outputs/v3-expanded/splits/val.jsonl').read_text(encoding='utf-8').splitlines()]}
    for name,data in all_sets.items():
        dest=a.output/f'splits/{name}.jsonl'
        with dest.open('x',encoding='utf-8',newline='\n') as f:
            for r in data:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        inventory[name]=dict(file=dest.as_posix(),sha256=file_hash(dest),articles=len(data),expected_targets_with_eos=sum(target_count(r) for r in data))
    manifest=dict(version='continuation-pilot-v1',source={'narrative':'See source-notices.json; synthetic/translated stories, filtered; not factual evidence.',
        'wiki_parent':'outputs/v3-expanded/manifest-256.json'},tokenizer={'file':tokenizer_path.as_posix(),'sha256':file_hash(tokenizer_path),'vocab_size':8192,'special_token_ids':special},
        batch_contract={'context_length':256,'target_ignore_index':-100,'padding_side':'right'},split={'files':inventory},
        design={'grouping':'Exact original/text, normalized paragraph >=120 chars and shared 32-word spans; before augmentation/split.',
                'limitations':['Synthetic translated stories can retain semantic/translation errors.','Near-paraphrase overlap is not ruled out.','Pilot data is not certified production prose.','Original narratives may have invented names and narrow themes.']})
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    control=json.loads(json.dumps(manifest));control['version']='continuation-pilot-v1-control';control['split']['files']['train']=inventory['control']
    (a.output/'control-manifest.json').write_text(json.dumps(control,ensure_ascii=False,indent=2),encoding='utf-8')
    audit=dict(candidate_count=30000,filter_rejections=dict(counts),unique_sources=len(rows),groups=groups,source_split_counts={s:len(r) for s,r in splits.items()},
        narrative_train_targets=narrative_tokens,wiki_replay_targets=replay_tokens,replay_fraction=replay_tokens/(narrative_tokens+replay_tokens),
        source_counts=dict(Counter(r['source'] for r in rows)),rejected=rejected)
    (a.output/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    notices={'translation':json.loads(Path('runs/continuation-recovery-20261129/raw/source.json').read_text()),
             'original':{'repository':'Dxniz/TinyStories-Multilingual','revision':'51c98d89398e26e680551d38102a5cae59388648','license':'apache-2.0','synthetic':True},
             'wiki':{'repository':'wikimedia/wikipedia','revision':'859a94672c6c0a0cfd1c19c5506d02e0e4604cda','license':'cc-by-sa-3.0/gfdl','attribution':'Vietnamese Wikipedia contributors; per-row URL'}}
    (a.output/'source-notices.json').write_text(json.dumps(notices,ensure_ascii=False,indent=2),encoding='utf-8')
    sample=sorted(splits['train'],key=lambda r:digest('review-1911:'+r['id']))[:24]
    (a.output/'training-reading-sample.json').write_text(json.dumps(sample,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k!='rejected'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
