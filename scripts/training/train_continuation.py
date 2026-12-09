"""Weights-only continuation with equal full-token updates in both data arms."""
import argparse
from pathlib import Path
import torch
from data.packed_continuation_dataset import PackedContinuationDataset
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from train.checkpoint import load_checkpoint
from train.common import data_provenance,file_hash,read_json,seed_everything,source_provenance
from train.trainer import TrainConfig,train_model
from scripts.training.train_quality import initialize
from data.continuation_scope import verify_scope


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--init',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--resume',type=Path);p.add_argument('--stop-after-steps',type=int)
    p.add_argument('--token-cache-directory',type=Path,help='Optional verified encoding cache; source hashes are still checked.')
    a=p.parse_args();torch.set_num_threads(2);cfg=read_json(a.config);settings=TrainConfig(**cfg['train'])
    seed_everything(settings.seed);mc=read_json(cfg['model_config'])
    scope_check=verify_scope(read_json(cfg['manifest']),a.init)
    provenance={**data_provenance('.',cfg['manifest']),**source_provenance(Path('.'),schema=2),
        'purpose':'controlled_natural_continuation_recovery','initialization_checkpoint_sha256':file_hash(a.init),
        'packing':'Full 256-target blocks of concatenated BOS/text/EOS documents; final short block dropped; document-local validation.',
        'initialization':'Project-trained v3 weights only; fresh optimizer/RNG/schedule; same architecture and positions.'}
    if scope_check is not None:provenance['scope_verification']=scope_check
    saved=load_checkpoint(a.init)
    if saved['provenance']['tokenizer_sha256']!=provenance['tokenizer_sha256']:raise ValueError('Tokenizer mismatch')
    model=initialize(saved,mc);del saved
    train=PackedContinuationDataset(manifest_path=cfg['manifest'],full_batch_size=settings.batch_size,
        token_cache_directory=a.token_cache_directory)
    val=NextTokenDataset('val',manifest_path=cfg['manifest'],token_cache_directory=a.token_cache_directory)
    if train.context_length!=mc['context_length']:raise ValueError('Context mismatch')
    if settings.max_steps is None or settings.max_steps*settings.batch_size>len(train)*settings.epochs:
        raise ValueError('Fixed target budget exceeds the configured epochs')
    print('train_blocks',len(train),'targets_per_update',settings.batch_size*train.context_length,flush=True)
    result=train_model(model,train,build_dataloader(val,batch_size=settings.batch_size),settings,a.run_dir,
        provenance,mc,resume=a.resume,stop_after_steps=a.stop_after_steps)
    print(result['status'],result['state'],flush=True)


if __name__=='__main__':main()
