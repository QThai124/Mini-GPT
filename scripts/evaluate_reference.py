"""Audit real-corpus retrieval, separating title lookup from general QA claims."""
import argparse
import hashlib
import heapq
import json
from pathlib import Path
import statistics
import time

from inference.retrieval import ReferenceSearch, normalize
from train.common import file_hash, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--index',type=Path,default=Path('artifacts/knowledge/wiki-reference-v3-alias'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--regression-after-alias-fix',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    pool=[]
    with a.corpus.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if not 4<=len(row['title'])<=80:continue
            rank=int(hashlib.sha256(('reference-eval-v1:'+row['id']).encode()).hexdigest(),16)
            item=(-rank,row['id'],row['title'])
            if len(pool)<100:heapq.heappush(pool,item)
            elif rank<-pool[0][0]:heapq.heapreplace(pool,item)
    questions=[]
    for _,identifier,title in sorted(pool,reverse=True):
        questions += [{'group':'exact_title','query':title,'expected_id':identifier},
                      {'group':'unaccented_title','query':normalize(title)+' la gi?','expected_id':identifier}]
    for title in ('Huế','Đồng bằng sông Cửu Long','Định lý Pythagoras','Quang học','Thuật toán','Hệ điều hành',
                  'Sông Hồng','Ludwig van Beethoven','Marie Curie','Nguyễn Du','Truyện Kiều','Chùa Một Cột',
                  'Vũ trụ','Trái Đất','Sao Hỏa','Nước','Cacbon','Phở','Bánh chưng','Điện Biên Phủ'):
        expected='Carbon' if a.regression_after_alias_fix and title=='Cacbon' else title
        questions.append({'group':'curated_topic','query':title+' là gì?','expected_title':expected})
    for query in ('Thời tiết Đà Nẵng hôm nay','Chủ tịch nước hiện nay','Dân số Hà Nội năm 2026',
                  'Giá bitcoin hôm nay','Tin mới nhất về Việt Nam'):
        questions.append({'group':'current','query':query,'expected_status':'needs_current_source'})
    for query in ('zxqvpl','zzzz thủ đô yyyyy','qzvxplr 87291','zzxyqx là gì','plqzzvtr Hà Nội'):
        questions.append({'group':'unknown','query':query,'expected_status':'not_found'})
    write_json(a.output/'design-lock.json',{'query_selection':'100 lowest SHA256(article ID), exact/unaccented title pairs; 20 fixed topics; 10 abstention cases',
        'not_a_qa_benchmark':True,'regression_after_alias_fix':a.regression_after_alias_fix,
        'corpus_sha256':file_hash(a.corpus),'index_sha256':file_hash(a.index/'knowledge.sqlite'),
        'search_source_sha256':file_hash('inference/retrieval.py'),'questions':questions})
    begin=time.perf_counter();engine=ReferenceSearch(a.index);load_seconds=time.perf_counter()-begin
    results=[];wanted=set()
    for question in questions:
        begin=time.perf_counter();result=engine.search(question['query']);seconds=time.perf_counter()-begin
        sources=result['sources'];wanted.update(r['article_id'] for r in sources)
        expected=question.get('expected_id')
        matches=[r['article_id']==expected if expected is not None else r['title']==question.get('expected_title') for r in sources]
        results.append({**question,'result':result,'seconds':seconds,'hit1':bool(matches and matches[0]),'hit3':any(matches),
                        'status_correct':result['status']==question.get('expected_status') if 'expected_status' in question else None})
    originals={}
    with a.corpus.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['id'] in wanted:originals[row['id']]=row
    quoted=0
    for row in results:
        for source in row['result']['sources']:
            original=originals[source['article_id']]
            assert source['excerpt'] in original['text']
            assert source['url']==original['url'] and source['title']==original['title']
            quoted+=1
    groups={}
    for name in sorted({r['group'] for r in results}):
        rows=[r for r in results if r['group']==name]
        groups[name]={'queries':len(rows),'hit_at_1':sum(r['hit1'] for r in rows)/len(rows),
                      'hit_at_3':sum(r['hit3'] for r in rows)/len(rows)}
        if rows[0]['status_correct'] is not None:groups[name]['correct_abstention_rate']=sum(r['status_correct'] for r in rows)/len(rows)
    latencies=sorted(r['seconds'] for r in results)
    summary={'groups':groups,'total_queries':len(results),'verified_exact_source_excerpts':quoted,
             'regression_after_alias_fix':a.regression_after_alias_fix,
             'all_quotes_and_urls_match_corpus':True,'index_load_checksum_seconds':load_seconds,
             'median_query_seconds':statistics.median(latencies),'p95_query_seconds':latencies[int(.95*(len(latencies)-1))],
             'scope':'Source lookup only; title cases are covered by construction. No claim of general question answering, factual verification, or current information.'}
    write_json(a.output/'results.json',results);write_json(a.output/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
