"""Short-prefix continuation supervision from contiguous training text only."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import Dataset
from data.vi_tokenizer import load_text_tokenizer


def make_example(body_ids, prefix_length, *, target_length=64, bos=0):
    if not 1 <= prefix_length or len(body_ids) < prefix_length + target_length:
        raise ValueError('Insufficient contiguous continuation')
    seq = torch.tensor([bos, *body_ids[:prefix_length + target_length]], dtype=torch.long)
    targets = seq[1:].clone()
    targets[:prefix_length] = -100
    return {'input_ids': seq[:-1], 'targets': targets}


class PrefixContinuationDataset(Dataset):
    """Sentence-start crops, 1–32 prefix tokens, exactly 64 supervised targets.

    Each crop starts BOS at position zero, as interactive continuation does.
    A document contributes roughly one crop per 64 original tokens; this keeps
    Wikipedia replay near its original target share, rather than its row share.
    This changes supervision and context lengths, not the reference text.
    """
    def __init__(self, manifest_path, *, full_batch_size=128, seed=19207):
        if type(full_batch_size) is not int or full_batch_size < 1:
            raise ValueError('Full batch size must be a positive integer')
        m = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
        rec = m['split']['files']['train']
        raw = Path(rec['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != rec['sha256']: raise ValueError('Training hash mismatch')
        tok = load_text_tokenizer(m['tokenizer']['file'], expected_sha256=m['tokenizer']['sha256'])
        self.context_length = m['batch_contract']['context_length']
        if self.context_length < 96: raise ValueError('Prefix continuation requires context at least 96')
        self.ignore_index = m['batch_contract']['target_ignore_index']
        self.special_token_ids = m['tokenizer']['special_token_ids']
        self.vocab_size = m['tokenizer']['vocab_size']
        self.examples = []
        provenance = []
        for line in raw.splitlines():
            row = json.loads(line); text = row['text']
            original_length = len(tok.encode(text, add_special_tokens=False).ids)
            candidates = [0] + [x.end() for x in re.finditer(r'[.!?…]+["”’\')]*\s+', text) if len(text)-x.end() >= 240]
            for index in range(max(1, round((original_length + 1) / 64))):
                key = hashlib.sha256(f'{seed}:{row["id"]}:{index}'.encode()).digest()
                start = candidates[int.from_bytes(key[:8], 'big') % len(candidates)]
                piece = text[start:start+1200]
                ids = tok.encode(piece, add_special_tokens=False).ids
                if start + 1200 >= len(text): ids.append(self.special_token_ids['<eos>'])
                if len(ids) < 65:
                    start = 0; piece = text[:1200]; ids = tok.encode(piece, add_special_tokens=False).ids
                    if len(text) <= 1200: ids.append(self.special_token_ids['<eos>'])
                if len(ids) < 65: continue
                prefix = 1 + int.from_bytes(key[8:16], 'big') % min(32, len(ids) - 64)
                self.examples.append(make_example(ids, prefix, bos=self.special_token_ids['<bos>']))
                provenance.append((row['id'], start, prefix, row['source']))
        order = sorted(range(len(self.examples)), key=lambda i: hashlib.sha256(
            f'prefix-order:{seed}:{provenance[i]}'.encode()).digest())
        order = order[:len(order)//full_batch_size*full_batch_size]
        self.examples = [self.examples[i] for i in order]
        provenance = [provenance[i] for i in order]
        self.target_count = len(self.examples) * 64
        self.source_counts = dict(Counter(x[3] for x in provenance))
        self.crop_sha256 = hashlib.sha256(json.dumps(provenance).encode()).hexdigest()
        self.crop_provenance = provenance
        if not self.examples: raise ValueError('No full training batches')

    def __len__(self): return len(self.examples)
    def __getitem__(self, index): return {k: v.clone() for k, v in self.examples[index].items()}
