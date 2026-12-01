"""Save every locked development completion and document-local validation."""
import argparse,json
from pathlib import Path
import torch
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig,generate
from evaluate.metrics import evaluate
from train.checkpoint import load_checkpoint
from train.common import create_model,file_hash,read_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--device',default='cuda');p.add_argument('--acceptance',action='store_true')
    a=p.parse_args();a.output.mkdir(exist_ok=False);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    saved=load_checkpoint(a.checkpoint)
    model_config={**saved['model_config'],'attention_backend':'manual'}
    model=create_model(model_config).to(a.device);model.load_state_dict(saved['model'],strict=True);model.eval()
    manifest=read_json(a.manifest);tokenizer=load_text_tokenizer(manifest['tokenizer']['file'],expected_sha256=manifest['tokenizer']['sha256'])
    if saved['provenance']['tokenizer_sha256']!=manifest['tokenizer']['sha256']:raise ValueError('Tokenizer mismatch')
    spec=read_json('configs/continuation_eval.json');settings=GenerationConfig(**spec['generation'])
    prompts=spec['acceptance'] if a.acceptance else spec['development']+spec['regression']
    rows=[]
    for prompt in prompts:
        r=generate(model,tokenizer,prompt['prompt'],settings,special_ids=manifest['tokenizer']['special_token_ids'],device=a.device)
        rows.append({**r,**prompt})
    (a.output/'samples.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    metrics={}
    for split in ['val','wiki_val']:
        data=NextTokenDataset(split,manifest_path=a.manifest)
        metrics[split]=evaluate(model,build_dataloader(data,batch_size=32),device=a.device,expected_targets=data.target_count)
        print(split,metrics[split],flush=True)
    receipt=dict(checkpoint=str(a.checkpoint),checkpoint_sha256=file_hash(a.checkpoint),manifest_sha256=file_hash(a.manifest),
                 evaluation_spec_sha256=file_hash('configs/continuation_eval.json'),device=a.device,attention_backend='manual',tf32=False,metrics=metrics,samples=len(rows),acceptance=a.acceptance)
    (a.output/'metrics.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
