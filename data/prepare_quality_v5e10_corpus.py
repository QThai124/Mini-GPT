"""Conservative training-only quarantine of visibly broken Wikipedia records.

Retained rows and both evaluation splits remain byte-identical to the parent.
Whole-article removal avoids manufacturing new paragraph adjacencies or facts.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil

from data.vi_tokenizer import encode_document,load_text_tokenizer

CAPTION=re.compile(r'^(?:nhỏ|thumb|thumbnail|khung|frameless)\s*\|',re.I)
MISSING_AREA=re.compile(r'\bcó diện tích\s+(?:km[²2]?|m[²2]|ha)\s*[,.;]',re.I)
MISSING_POPULATION=re.compile(r'\bdân số(?:\s+(?:là|đạt))?\s+người\s*[,.;]',re.I)
MISSING_NAMED_OBJECT=re.compile(r'\b(?:quận lỵ đóng ở|tên khai sinh là)\s*(?:$|[.;]|\(\s*\d)',re.I)
MISSING_AREA_CLAUSE=re.compile(r'\bcó diện tích\s+và\s+(?:bao gồm|được)\b',re.I)


def rejection_reasons(text):
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    reasons=set()
    if '\ufffd' in text:reasons.add('replacement_character')
    if any(CAPTION.search(line) for line in lines):reasons.add('residual_caption_prefix')
    if lines and re.match(r'^(?:[,;:]|là\s+(?:một|những)\b)',lines[0]):
        reasons.add('lead_missing_subject')
    for name,pattern in [('missing_area_value',MISSING_AREA),('missing_population_value',MISSING_POPULATION),
                         ('missing_named_object',MISSING_NAMED_OBJECT),('missing_area_clause_value',MISSING_AREA_CLAUSE)]:
        if any(pattern.search(line) for line in lines):reasons.add(name)
    return sorted(reasons)


def file_hash(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=Path('outputs/quality-v5e7b-corpus/manifest-256.json'))
    p.add_argument('--output',type=Path,default=Path('outputs/quality-v5e10-corpus'))
    args=p.parse_args();parent=json.loads(args.parent.read_text(encoding='utf-8'))
    args.output.mkdir(exist_ok=False);(args.output/'splits').mkdir();(args.output/'tokenizer').mkdir()
    tok=parent['tokenizer'];tokenizer_path=args.output/'tokenizer/tokenizer.json'
    assert file_hash(tok['file'])==tok['sha256']
    shutil.copyfile(tok['file'],tokenizer_path)
    tokenizer=load_text_tokenizer(tokenizer_path,expected_sha256=tok['sha256'])
    inventory={};removed=[];counts=Counter();training_rows=0;targets=0;size=0
    for split,spec in parent['split']['files'].items():
        source=Path(spec['file']);assert file_hash(source)==spec['sha256']
        output=args.output/f'splits/{split}.jsonl'
        if split!='train':
            shutil.copyfile(source,output)
            assert file_hash(output)==spec['sha256']
            inventory[split]={**spec,'file':output.as_posix()}
            continue
        with source.open('rb') as src,output.open('xb') as dst:
            for index,line in enumerate(src):
                row=json.loads(line);reasons=rejection_reasons(row['text']);training_rows+=1
                if reasons:
                    removed.append(dict(id=row['id'],title=row['title'],url=row['url'],reasons=reasons,
                        row_sha256=hashlib.sha256(line).hexdigest(),text_bytes=len(row['text'].encode())))
                    counts.update(reasons)
                    continue
                targets+=len(encode_document(tokenizer,row['text'],tok['special_token_ids']))-1
                size+=len(row['text'].encode());dst.write(line)
                if (index+1)%10000==0:print('SCANNED',index+1,'QUARANTINED',len(removed),flush=True)
        assert training_rows==spec['articles'] and len(removed)<training_rows*.2
        inventory[split]=dict(file=output.as_posix(),sha256=file_hash(output),articles=training_rows-len(removed),
            expected_targets_with_eos=targets,text_bytes_utf8=size)
        assert file_hash(source)==spec['sha256']
    assert {'train','val','test'}==set(inventory)
    audit=dict(parent_manifest=args.parent.as_posix(),parent_manifest_sha256=file_hash(args.parent),
        training_articles_before=training_rows,training_articles_after=training_rows-len(removed),
        removed_articles=len(removed),reason_counts=dict(counts),quarantine=removed,
        policy='Only whole training articles removed; retained raw JSONL lines and val/test copied byte-for-byte.',
        limitations=['Conservative surface-pattern quarantine may discard valid material; it does not certify factual accuracy.',
            'Empty parentheses, source dates, imperfect grammar and unverified claims can remain.',
            'No article moved across splits, no new text generated, no model test opened.'])
    write_json(args.output/'audit.json',audit)
    for context in (256,512):
        manifest=deepcopy(parent)
        manifest.update(version=f'quality-v5e10-corpus-c{context}',
            tokenizer={**tok,'file':tokenizer_path.as_posix()},split={**parent['split'],'files':inventory,'audit':'audit.json'},
            parent_manifest_sha256=file_hash(args.parent))
        manifest['batch_contract']['context_length']=context
        manifest['selection']['refinement']=dict(policy=audit['policy'],audit_sha256=file_hash(args.output/'audit.json'),
            limitations=audit['limitations'])
        write_json(args.output/f'manifest-{context}.json',manifest)
    print(json.dumps(dict(counts=dict(counts),splits=inventory),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
