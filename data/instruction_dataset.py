"""Answer-only causal examples; prompts remain visible but never become targets."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from data.vi_tokenizer import load_text_tokenizer, SPECIAL_TOKENS
from train.common import file_hash, read_json


def encode_pair(tokenizer, prompt, response, context_length, special_ids):
    # Separate encoding is intentional: inference encodes this exact prompt prefix.
    p = tokenizer.encode(prompt, add_special_tokens=False).ids
    a = tokenizer.encode(response, add_special_tokens=False).ids
    reserved = set(special_ids.values())
    if not p or not a or not reserved.isdisjoint(p + a):
        raise ValueError('Empty prompt/answer or reserved control token')
    ids = [special_ids['<bos>'], *p, *a, special_ids['<eos>']]
    if len(ids) - 1 > context_length:
        raise ValueError('Instruction example exceeds context; never silently truncate answers')
    x = torch.tensor(ids[:-1], dtype=torch.long)
    y = torch.tensor(ids[1:], dtype=torch.long)
    y[: len(p)] = -100
    return {'input_ids': x, 'targets': y}


class InstructionDataset(Dataset):
    def __init__(self, split, project_root='.', *, manifest_path):
        root = Path(project_root)
        manifest = read_json(root / manifest_path)
        if manifest.get('task') != 'answer_only_instruction':
            raise ValueError('Expected an answer-only instruction manifest')
        record = manifest['split']['files'][split]
        path = root / record['file']
        if file_hash(path) != record['sha256']:
            raise ValueError('Instruction split checksum mismatch')
        spec = manifest['tokenizer']
        self.tokenizer = load_text_tokenizer(root / spec['file'], expected_sha256=spec['sha256'])
        self.special_token_ids = {k: self.tokenizer.token_to_id(k) for k in SPECIAL_TOKENS}
        if self.special_token_ids != spec['special_token_ids'] or self.tokenizer.get_vocab_size() != spec['vocab_size']:
            raise ValueError('Tokenizer contract mismatch')
        self.split = split
        self.context_length = manifest['batch_contract']['context_length']
        self.ignore_index = -100
        self.examples = []
        self.records = []
        self.target_count = 0
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                item = json.loads(line)
                encoded = encode_pair(
                    self.tokenizer, item['prompt'], item['response'], self.context_length, self.special_token_ids
                )
                self.examples.append(encoded)
                self.records.append(item)
                self.target_count += int((encoded['targets'] != -100).sum())
        if (
            not self.examples
            or len(self.examples) != record['examples']
            or self.target_count != record['expected_targets_with_eos']
        ):
            raise ValueError('Instruction example/answer target count differs from manifest')

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return {k: v.clone() for k, v in self.examples[index].items()}
