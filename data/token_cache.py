"""Optional, verified cache of document encodings; never cache split decisions."""

import hashlib
import json
from pathlib import Path

import tokenizers
import torch

from . import vi_tokenizer


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cache_identity(split, record, config):
    return dict(
        schema=1,
        split=split,
        source_sha256=record['sha256'],
        articles=record['articles'],
        targets=record['expected_targets_with_eos'],
        tokenizer_sha256=config['sha256'],
        vocab_size=config['vocab_size'],
        special_ids=config['special_token_ids'],
        tokenizers_version=tokenizers.__version__,
        encoding_module_sha256=file_sha(vi_tokenizer.__file__),
        dataset_module_sha256=file_sha(Path(__file__).with_name('next_token_dataset.py')),
    )


def cache_path(directory, identity):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return Path(directory) / key


def validate_tensors(payload, identity):
    if not isinstance(payload, dict) or set(payload) != {'token_ids', 'lengths'}:
        raise ValueError('Invalid token cache payload')
    ids, lengths = payload['token_ids'], payload['lengths']
    if any(
        not isinstance(t, torch.Tensor) or t.dtype != torch.long or t.ndim != 1 or t.device.type != 'cpu'
        for t in (ids, lengths)
    ):
        raise ValueError('Token cache requires one-dimensional CPU int64 tensors')
    if (
        len(lengths) != identity['articles']
        or not len(lengths)
        or bool((lengths < 2).any())
        or int(lengths.sum()) != len(ids)
        or len(ids) - len(lengths) != identity['targets']
    ):
        raise ValueError('Token cache document/target counts differ')
    if int(ids.min()) < 0 or int(ids.max()) >= identity['vocab_size']:
        raise ValueError('Token cache vocabulary bounds differ')
    ends = lengths.cumsum(0)
    starts = ends - lengths
    special = identity['special_ids']
    if not bool((ids[starts] == special['<bos>']).all()) or not bool((ids[ends - 1] == special['<eos>']).all()):
        raise ValueError('Token cache document boundaries differ')
    for name, token in special.items():
        expected = len(lengths) if name in ('<bos>', '<eos>') else 0
        if int((ids == token).sum()) != expected:
            raise ValueError('Token cache contains misplaced reserved IDs')
    return ids, lengths.tolist()


def read_cache(directory, identity):
    path = cache_path(directory, identity)
    if not path.exists():
        return None
    # An interrupted write or changed cache fails closed. It must not silently
    # rebuild and conceal a damaged artifact during an experiment.
    try:
        metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        if metadata['identity'] != identity or file_sha(path / 'tokens.pt') != metadata['tokens_sha256']:
            raise ValueError('Token cache identity or checksum differs')
        payload = torch.load(path / 'tokens.pt', map_location='cpu', weights_only=True)
        return validate_tensors(payload, identity)
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f'Incomplete token cache: {path}') from exc


def write_cache(directory, identity, ids, lengths):
    payload = dict(token_ids=ids, lengths=torch.tensor(lengths, dtype=torch.long))
    validate_tensors(payload, identity)
    path = cache_path(directory, identity)
    path.mkdir(parents=True, exist_ok=False)
    torch.save(payload, path / 'tokens.pt')
    metadata = dict(identity=identity, tokens_sha256=file_sha(path / 'tokens.pt'))
    (path / 'metadata.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n', encoding='utf-8')
