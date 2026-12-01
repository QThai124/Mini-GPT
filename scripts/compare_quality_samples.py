"""Generate every predeclared v2/v3 sample and retain mechanical diagnostics."""
import argparse
from collections import defaultdict
from pathlib import Path
import statistics
import time

from evaluate.generation import GenerationConfig
from inference.engine import InferenceEngine
from train.common import file_hash, read_json, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design',type=Path,default=Path('outputs/quality-v3/qualitative-design.json'))
    p.add_argument('--output',type=Path,default=Path('outputs/quality-v3/samples'))
    a=p.parse_args();design=read_json(a.design);a.output.mkdir(parents=True,exist_ok=False)
    write_json(a.output/'design.json',{**design,'design_sha256':file_hash(a.design)})
    rows=[];markdown=['# Toàn bộ mẫu so sánh v2/v3','',
        'Đây là mẫu sinh cố định, không phải benchmark độ đúng hay đánh giá người. Greedy lặp cùng đầu ra khi đổi seed.','']
    for bundle in design['models']:
        engine=InferenceEngine(Path('artifacts/models')/bundle)
        for profile,params in design['profiles'].items():
            for seed in design['seeds']:
                for prompt in design['prompts']:
                    config=GenerationConfig(**params,seed=seed,max_new_tokens=design['max_new_tokens'],
                                            context_length=engine.manifest['batch_contract']['context_length'])
                    start=time.perf_counter();result=engine.complete(prompt,config);seconds=time.perf_counter()-start
                    ids=result['new_token_ids'];grams=[tuple(ids[i:i+3]) for i in range(len(ids)-2)]
                    repeat=1-len(set(grams))/len(grams) if grams else 0
                    row={'model':bundle,'profile':profile,'seconds_cpu':seconds,'trigram_repeat_fraction':repeat,
                         'replacement_characters':result['continuation'].count('\ufffd'),'result':result}
                    rows.append(row)
                    markdown += [f'## {bundle} / {profile} / seed {seed} / {prompt}','',result['text'],'']
        del engine
    write_json(a.output/'all.json',rows)
    groups=defaultdict(list)
    for row in rows:groups[(row['model'],row['profile'])].append(row)
    summary=[]
    for (model,profile),group in groups.items():
        summary.append({'model':model,'profile':profile,'samples':len(group),
                        'mean_token_trigram_repeat':statistics.mean(r['trigram_repeat_fraction'] for r in group),
                        'replacement_characters':sum(r['replacement_characters'] for r in group),
                        'mean_seconds_cpu':statistics.mean(r['seconds_cpu'] for r in group)})
    write_json(a.output/'summary.json',summary)
    (a.output/'all.md').write_text('\n'.join(markdown),encoding='utf-8')
    print(f'Wrote all {len(rows)} fixed samples')


if __name__=='__main__':main()
