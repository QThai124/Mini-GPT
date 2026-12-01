"""Paired real-checkpoint CPU/CUDA decoding timings and exact output comparison."""
import argparse
from dataclasses import replace
from pathlib import Path
import statistics
import time

import torch

from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, generate
from train.checkpoint import load_checkpoint
from train.common import create_model, file_hash, read_json, source_provenance, write_json
from train.runtime import runtime_provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--max-new-tokens',type=int,default=64)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    if args.repeats<1: raise ValueError('Need at least one measured repetition')
    torch.set_num_threads(2)
    saved=load_checkpoint(args.checkpoint)
    tokenizer=load_text_tokenizer(args.tokenizer,expected_sha256=saved['provenance']['tokenizer_sha256'])
    model=create_model(saved['model_config']).to(args.device).eval();model.load_state_dict(saved['model'])
    if saved['model_config']['model_type']!='gpt': raise ValueError('GPT checkpoints only')
    cases=read_json(args.cases)
    if not isinstance(cases,list) or not cases:raise ValueError('Need a nonempty JSON list of development prompts')
    special={k:tokenizer.token_to_id(k) for k in ('<bos>','<eos>','<pad>')}
    def sync():
        if args.device=='cuda':torch.cuda.synchronize()
    rows=[]
    for row in cases:
        prompt=row['prompt'];length=1+len(tokenizer.encode(prompt,add_special_tokens=False).ids)
        available=saved['model_config']['context_length']-length+1
        if available<1:raise ValueError('Do not truncate benchmark evidence')
        cfg=GenerationConfig(max_new_tokens=min(args.max_new_tokens,available),greedy=True,valid_utf8=True,
            context_length=saved['model_config']['context_length'])
        timings={False:[],True:[]};outputs={}
        # Warm both paths, then alternate order to reduce warm-up/order bias.
        for enabled in (False,True):
            generate(model,tokenizer,prompt,replace(cfg,use_kv_cache=enabled),special_ids=special,device=args.device)
        for repeat in range(args.repeats):
            for enabled in ((False,True) if repeat%2==0 else (True,False)):
                sync();start=time.perf_counter()
                result=generate(model,tokenizer,prompt,replace(cfg,use_kv_cache=enabled),special_ids=special,device=args.device)
                sync();timings[enabled].append(time.perf_counter()-start)
                if enabled in outputs:assert outputs[enabled]['new_token_ids']==result['new_token_ids']
                outputs[enabled]=result
        matched=all(outputs[False][k]==outputs[True][k] for k in ('new_token_ids','continuation','stop'))
        record=dict(id=row['id'],prompt_tokens=length,generated_tokens=len(outputs[False]['new_token_ids']),
            outputs_equal=matched,uncached_seconds=timings[False],cached_seconds=timings[True],
            speedup=statistics.median(timings[False])/statistics.median(timings[True]),
            uncached_output=outputs[False],cached_output=outputs[True])
        rows.append(record)
        print(row['id'],'equal',matched,'speedup',round(record['speedup'],3),flush=True)
    full=sum(statistics.median(r['uncached_seconds']) for r in rows)
    cached=sum(statistics.median(r['cached_seconds']) for r in rows)
    write_json(args.output,dict(checkpoint_sha256=file_hash(args.checkpoint),cases_sha256=file_hash(args.cases),
        tokenizer_sha256=file_hash(args.tokenizer),source=source_provenance(Path('.'),schema=2),
        runtime=runtime_provenance(torch.device(args.device),'fp32'),repeats=args.repeats,
        all_outputs_equal=all(r['outputs_equal'] for r in rows),aggregate_speedup=full/cached,
        uncached_total_median_seconds=full,cached_total_median_seconds=cached,results=rows,
        scope='Real-checkpoint paired single-request generation benchmark including UTF8 filtering, excluding model load. Development cases; not quality acceptance.',
        limitation='Numerical operation shapes change; exact outputs on these cases do not guarantee bitwise logits or universal generation equality.'))


if __name__=='__main__':main()
