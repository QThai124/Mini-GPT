"""Explicit new-domain warm start: weights only, fresh optimizer and recorded lineage.

Only the context length (longer), the attention backend and the dropout rate may differ from
the saved model; none of them changes the weights. GPT and LSTM models are supported; the
model type cannot change. Data windows may be shorter than a GPT's context."""

import argparse
from pathlib import Path

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from train.checkpoint import load_checkpoint
from train.common import create_model, data_provenance, file_hash, read_json, seed_everything, source_provenance
from train.trainer import TrainConfig, train_model


def initialize(saved, model_config):
    old = saved['model_config']
    kind = old.get('model_type', 'gpt')
    if kind not in ('gpt', 'lstm') or model_config.get('model_type', 'gpt') != kind:
        raise ValueError('Warm start keeps the model type, GPT or LSTM')
    for key in set(old) | set(model_config):
        if key not in ('context_length', 'attention_backend', 'dropout') and old.get(key) != model_config.get(key):
            raise ValueError(f'Changed architecture: {key}')
    model = create_model(model_config)
    state = dict(saved['model'])
    key = 'position_embedding.weight'
    if kind == 'gpt' and model_config['context_length'] < old['context_length']:
        raise ValueError('Context cannot shrink')
    if kind == 'gpt' and model_config['context_length'] != old['context_length']:
        original = state[key]
        expanded = model.state_dict()[key].clone()
        expanded[: len(original)] = original
        for i in range(len(original), len(expanded)):
            expanded[i] = original[i % len(original)] + torch.randn_like(original[0]) * 0.01
        state[key] = expanded
    model.load_state_dict(state, strict=True)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop-after-steps', type=int)
    p.add_argument(
        '--token-cache-directory', type=Path, help='Optional verified encoding cache; source hashes are still checked.'
    )
    a = p.parse_args()
    torch.set_num_threads(2)
    cfg = read_json(a.config)
    settings = TrainConfig(**cfg['train'])
    seed_everything(settings.seed)
    model_config = read_json(cfg['model_config'])
    provenance = {
        **data_provenance(Path('.'), cfg['manifest']),
        **source_provenance(Path('.'), schema=cfg.get('source_hash_schema', 1)),
        'purpose': cfg.get('purpose', 'quality_improvement_v3'),
        'initialization_checkpoint_sha256': file_hash(a.init),
        'initialization': 'Weights only; fresh optimizer/RNG/schedule; extra positions repeat old positions plus seeded N(0,0.01)',
    }
    saved = load_checkpoint(a.init)
    if saved['provenance']['tokenizer_sha256'] != provenance['tokenizer_sha256']:
        raise ValueError('Warm start tokenizer differs')
    model = initialize(saved, model_config)
    del saved
    train = NextTokenDataset('train', manifest_path=cfg['manifest'], token_cache_directory=a.token_cache_directory)
    val = NextTokenDataset('val', manifest_path=cfg['manifest'], token_cache_directory=a.token_cache_directory)
    if model_config.get('model_type', 'gpt') == 'gpt' and train.context_length > model_config['context_length']:
        raise ValueError('Data windows are longer than the model context')
    result = train_model(
        model,
        train,
        build_dataloader(val, batch_size=settings.batch_size),
        settings,
        a.run_dir,
        provenance,
        model_config,
        resume=a.resume,
        stop_after_steps=a.stop_after_steps,
    )
    print(result['status'], result['state'], flush=True)


if __name__ == '__main__':
    main()
