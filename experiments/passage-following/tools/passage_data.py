"""Passage-following examples as next-token pairs, and their mix with plain training windows."""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from data.vi_tokenizer import SPECIAL_TOKENS, load_text_tokenizer
from train.common import file_hash, read_json


def encode_examples(rows, tokenizer, special_ids, context_length, ignore_index=-100):
    """[(input_ids, targets)] for example rows. The tokens are <bos>, context, prompt, response, <eos>; the
    context and the prompt are encoded apart, as generation reads them (evaluate.generation.generate), and
    only the response and <eos> are targets."""
    if tokenizer.padding is not None or tokenizer.truncation is not None:
        raise ValueError("The tokenizer pads or truncates")
    encode = lambda key: [item.ids for item in tokenizer.encode_batch([row[key] for row in rows],
                                                                      add_special_tokens=False)]
    bos, eos = special_ids["<bos>"], special_ids["<eos>"]
    reserved = set(special_ids.values())
    pairs = []
    for context, prompt, response in zip(encode("context"), encode("prompt"), encode("response")):
        if not context or not prompt or not response:
            raise ValueError("An example has an empty part")
        if reserved & set(context + prompt + response):
            raise ValueError("An example spells a control token")
        ids = [bos, *context, *prompt, *response, eos]
        if len(ids) > context_length + 1:
            raise ValueError("An example is longer than the model context")
        targets = [ignore_index] * (len(context) + len(prompt)) + [*response, eos]
        pairs.append((torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(targets, dtype=torch.long)))
    return pairs


class PassageDataset(Dataset):
    """One split of a build_passage_v2 set; items are {"input_ids", "targets"} like plain windows."""

    def __init__(self, manifest_path, split, *, root=".", tokenizer_sha256=None):
        manifest_path = Path(manifest_path)
        manifest = read_json(manifest_path)
        record = manifest["split"]["files"][split]
        path = manifest_path.parent / f"{split}.jsonl"
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"{path} differs from its manifest")
        spec = manifest["tokenizer"]
        if tokenizer_sha256 is not None and spec["sha256"] != tokenizer_sha256:
            raise ValueError("The examples were built with another tokenizer")
        tokenizer = load_text_tokenizer(Path(root) / spec["file"], expected_sha256=spec["sha256"])
        self.split = split
        self.context_length = manifest["batch_contract"]["context_length"]
        self.ignore_index = manifest["batch_contract"]["target_ignore_index"]
        self.special_token_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
        self.rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.pairs = encode_examples(self.rows, tokenizer, self.special_token_ids, self.context_length,
                                     self.ignore_index)
        self.target_count = sum(int((targets != self.ignore_index).sum()) for _, targets in self.pairs)
        if len(self.rows) != record["examples"] or self.target_count != record["expected_targets_with_eos"]:
            raise ValueError(f"Example or target count differs from the manifest for {split}")
        self.sha256 = record["sha256"]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        inputs, targets = self.pairs[index]
        return {"input_ids": inputs.clone(), "targets": targets.clone()}


class MixedDataset(Dataset):
    """``size`` training items: passage-following examples and plain windows in one set.

    round(share * size) items are passage-following examples: whole passes over the examples, each pass in
    a new seeded order, the last one cut short. The other items are plain windows drawn without replacement.
    The trainer shuffles the items, so a batch holds both kinds in about these shares; with the token-mean
    loss every scored token of the batch weighs the same.
    """

    def __init__(self, plain, passage, *, size, share, seed):
        if not 0 <= share <= 1 or (share > 0 and passage is None):
            raise ValueError("share must be in [0, 1] and needs examples when positive")
        self.context_length = plain.context_length
        self.special_token_ids = plain.special_token_ids
        self.ignore_index = plain.ignore_index
        if passage is not None and (passage.context_length != self.context_length
                                    or passage.special_token_ids != self.special_token_ids
                                    or passage.ignore_index != self.ignore_index):
            raise ValueError("Examples and plain windows follow different contracts")
        self.plain, self.passage = plain, passage
        generator = torch.Generator().manual_seed(seed)
        examples = round(share * size)
        windows = size - examples
        if windows > len(plain):
            raise ValueError("More plain windows asked for than the split holds")
        order = []
        while len(order) < examples:
            order += torch.randperm(len(passage), generator=generator).tolist()
        self.items = [(True, index) for index in order[:examples]]
        self.items += [(False, index) for index in torch.randperm(len(plain), generator=generator)[:windows].tolist()]
        self.examples, self.windows = examples, windows

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        example, position = self.items[index]
        return self.passage[position] if example else self.plain[position]
