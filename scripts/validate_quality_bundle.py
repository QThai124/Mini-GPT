"""Validate the exported final model against its selected training checkpoint."""
from pathlib import Path
import threading
import time

import torch

from evaluate.generation import GenerationConfig
from inference.engine import InferenceEngine
from train.common import create_model, file_hash, read_json, write_json


def main():
    torch.set_num_threads(2)
    lock=read_json('outputs/quality-v3/selection-lock.json')
    path=Path(lock['selected']['folder'])/'best.pt'
    saved=torch.load(path,map_location='cpu',weights_only=False)
    original=create_model(saved['model_config']).eval();original.load_state_dict(saved['model'],strict=True)
    start=time.perf_counter();engine=InferenceEngine('artifacts/models/gpt-quality-v3')
    load_seconds=time.perf_counter()-start
    assert file_hash(path)==engine.info['checkpoint_sha256']==lock['checkpoint_sha256']
    assert engine.info['model_config']==saved['model_config']
    context=engine.manifest['batch_contract']['context_length']
    assert context==lock['selected']['context']
    cases=[]
    with torch.inference_mode():
        for length in (8,128,context):
            tokens=(torch.arange(length,dtype=torch.long).unsqueeze(0)*17)%8192
            expected=original(tokens);actual=engine.model(tokens)
            assert torch.equal(expected,actual)
            cases.append({'tokens':length,'bitwise_equal_logits':True})
    cancel=threading.Event();cancel.set()
    stopped=engine.complete('Hà Nội là',cancel_event=cancel)
    assert stopped['stop']=='cancelled' and stopped['new_token_ids']==[]
    long=engine.complete('Việt Nam là một quốc gia. '*200,
                         GenerationConfig(max_new_tokens=4,greedy=True,valid_utf8=True,context_length=context))
    assert long['context_truncated'] and len(long['new_token_ids'])<=4
    first=engine.complete('Hà Nội là',GenerationConfig(max_new_tokens=16,seed=42,valid_utf8=True,context_length=context))
    second=engine.complete('Hà Nội là',GenerationConfig(max_new_tokens=16,seed=42,valid_utf8=True,context_length=context))
    assert first==second
    write_json('outputs/quality-v3/bundle-validation.json',{'status':'verified','checkpoint_sha256':lock['checkpoint_sha256'],
        'bundle_files':engine.info['files'],'context_length':context,'parameters':engine.info['parameters'],
        'full_checkpoint_export_logit_cases':cases,'cancel_before_generation':'passed',
        'long_prompt_truncation':'passed','repeat_seed_same_result':'passed','cpu_bundle_load_seconds':load_seconds})
    print('Final bundle weights, logits, context, cancellation and seed verified')


if __name__=='__main__':main()
