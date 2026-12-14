"""Fine-tune this project's own GPT weights, using answer-only causal loss."""

import argparse
from pathlib import Path
import torch

from data.instruction_dataset import InstructionDataset
from data.next_token_loader import build_dataloader
from scripts.training.train_quality import initialize
from train.checkpoint import load_checkpoint
from train.common import data_provenance, file_hash, read_json, seed_everything, source_provenance
from train.trainer import TrainConfig, train_model


def check_resegmentation(old_path, new_path, saved_hash):
    """Allow one explicitly recorded segmentation change, with identical token IDs."""
    if file_hash(old_path) != saved_hash:
        raise ValueError('Resegmentation parent tokenizer differs from checkpoint')
    old, new = (read_json(path) for path in (old_path, new_path))
    pre = new['pre_tokenizer']
    expected = {
        'type': 'Sequence',
        'pretokenizers': [
            old['pre_tokenizer'],
            {'type': 'Split', 'pattern': {'Regex': '[0-9]'}, 'behavior': 'Isolated', 'invert': False},
        ],
    }
    if pre != expected or {**new, 'pre_tokenizer': old['pre_tokenizer']} != old:
        raise ValueError('Only ASCII digit segmentation with identical vocabulary/decoder is allowed')
    return {
        'parent_sha256': saved_hash,
        'new_sha256': file_hash(new_path),
        'change': 'Split ASCII digits after ByteLevel; unchanged vocabulary IDs/merges/normalizer/decoder; fresh optimizer',
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop-after-steps', type=int)
    a = p.parse_args()
    torch.set_num_threads(2)
    cfg = read_json(a.config)
    settings = TrainConfig(**cfg['train'])
    seed_everything(settings.seed)
    model_config = read_json(cfg['model_config'])
    provenance = {
        **data_provenance(Path('.'), cfg['manifest']),
        **source_provenance(Path('.'), schema=cfg.get('source_hash_schema', 1)),
        'purpose': cfg.get('purpose', 'instruction_v4'),
        'loss': 'answer tokens and EOS only; prompt targets masked; ' + settings.loss_reduction,
        'initialization_checkpoint_sha256': file_hash(a.init),
        'initialization': 'project GPT weights; fresh optimizer/RNG/schedule',
    }
    saved = load_checkpoint(a.init)
    old_backend = saved['model_config'].get('attention_backend', 'manual')
    new_backend = model_config.get('attention_backend', 'manual')
    if old_backend != new_backend:
        provenance['attention_implementation_change'] = {
            'from': old_backend,
            'to': new_backend,
            'note': 'Same causal attention parameters and shapes; floating-point results may differ; fresh optimizer',
        }
    if saved['provenance']['tokenizer_sha256'] != provenance['tokenizer_sha256']:
        if 'tokenizer_resegmentation_from' not in cfg:
            raise ValueError('Warm start tokenizer differs')
        spec = read_json(cfg['manifest'])['tokenizer']
        provenance['tokenizer_resegmentation'] = check_resegmentation(
            cfg['tokenizer_resegmentation_from'], spec['file'], saved['provenance']['tokenizer_sha256']
        )
    model = initialize(saved, model_config)
    del saved
    train = InstructionDataset('train', manifest_path=cfg['manifest'])
    val = InstructionDataset('val', manifest_path=cfg['manifest'])
    if train.context_length != model_config['context_length']:
        raise ValueError('Context mismatch')
    result = train_model(
        model,
        train,
        build_dataloader(val, settings.batch_size, dynamic_padding=settings.dynamic_padding),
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
