"""Score a checkpoint on a new domain explicitly; preserve both provenance records."""
import argparse
from pathlib import Path

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from evaluate.metrics import evaluate
from train.checkpoint import load_checkpoint
from train.common import create_model, data_provenance, file_hash, write_json
from train.runtime import configure_runtime
from train.trainer import TrainConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    if a.output.exists():raise FileExistsError(a.output)
    saved=load_checkpoint(a.checkpoint)
    provenance=data_provenance(Path('.'),a.manifest)
    if saved['provenance']['tokenizer_sha256']!=provenance['tokenizer_sha256']:
        raise ValueError('Comparisons require the identical tokenizer')
    if saved['model_config']['context_length']<provenance['context_length']:
        raise ValueError('Evaluation context exceeds model capacity')
    model=create_model(saved['model_config'])
    configure_runtime(TrainConfig(device='cuda',cudnn_enabled=True),model,torch.device('cuda'))
    model.to('cuda')
    model.load_state_dict(saved['model'])
    dataset=NextTokenDataset(a.split,manifest_path=a.manifest)
    result=evaluate(model,build_dataloader(dataset,batch_size=32),device='cuda',expected_targets=dataset.target_count)
    result.update(purpose='explicit_new_domain_evaluation',split=a.split,checkpoint_sha256=file_hash(a.checkpoint),
                  training_provenance=saved['provenance'],evaluation_provenance=provenance,
                  model_context=saved['model_config']['context_length'],evaluated_context=dataset.context_length)
    write_json(a.output,result);print(result['mean_nll'],result['perplexity'],flush=True)


if __name__=='__main__':main()
