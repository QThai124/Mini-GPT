"""Training items without a passage, and their place in the mix of passage-following examples and plain windows.

PromptOnlyDataset reads one model's rows of a base_sentences.py manifest. An item is <bos>, the prompt and the
new tokens that model wrote after it with the app's decoding when it read no passage (<eos> only where the
model itself ended with it); the loss covers the new tokens only. The token ids are those the model chose, not
a new encoding of the decoded text.

ThreeWayDataset is passage_data.MixedDataset with these items as a third kind. With the same seed and size it
draws the examples and the order of the plain windows exactly as MixedDataset does, keeps the first plain
windows of that order and puts the prompt-only items where the remaining plain windows stood. The trainer
shuffles item positions with its own seeded generator, so a run differs from the run without the third kind
only in the items at those positions.
"""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from data.vi_tokenizer import SPECIAL_TOKENS, load_text_tokenizer
from train.common import file_hash, read_json


class PromptOnlyDataset(Dataset):
    """The rows of one base model; items are {"input_ids", "targets"} like plain windows."""

    def __init__(self, manifest_path, base, *, root=".", tokenizer_sha256=None, checkpoint_sha256=None):
        manifest_path = Path(manifest_path)
        manifest = read_json(manifest_path)
        record = manifest["bases"][base]
        path = manifest_path.parent / record["file"]
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"{path} differs from its manifest")
        spec = manifest["tokenizer"]
        if tokenizer_sha256 is not None and spec["sha256"] != tokenizer_sha256:
            raise ValueError("The rows were written with another tokenizer")
        if checkpoint_sha256 is not None and record["checkpoint_sha256"] != checkpoint_sha256:
            raise ValueError("The rows were written by another model than the one the run starts from")
        tokenizer = load_text_tokenizer(Path(root) / spec["file"], expected_sha256=spec["sha256"])
        self.split = "train"
        self.context_length = manifest["batch_contract"]["context_length"]
        self.ignore_index = manifest["batch_contract"]["target_ignore_index"]
        self.special_token_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
        bos, eos = self.special_token_ids["<bos>"], self.special_token_ids["<eos>"]
        reserved = set(self.special_token_ids.values())
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != record["rows"]:
            raise ValueError("Row count differs from the manifest")
        self.rows = [row for row in rows if row["response_ids"]]
        encoded = tokenizer.encode_batch([row["prompt"] for row in self.rows], add_special_tokens=False)
        self.pairs = []
        for row, prompt in zip(self.rows, encoded):
            if prompt.ids != row["prompt_ids"]:
                raise ValueError("A prompt does not encode to its recorded tokens")
            if reserved & set(row["prompt_ids"] + row["response_ids"]):
                raise ValueError("A row spells a control token")
            answer = [*row["response_ids"], eos] if row["stop"] == "eos" else list(row["response_ids"])
            ids = [bos, *row["prompt_ids"], *answer]
            if len(ids) > self.context_length + 1:
                raise ValueError("A row is longer than the model context")
            targets = [self.ignore_index] * len(row["prompt_ids"]) + answer
            self.pairs.append((torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(targets, dtype=torch.long)))
        self.target_count = sum(int((targets != self.ignore_index).sum()) for _, targets in self.pairs)
        if len(self.rows) != record["items"] or self.target_count != record["targets"]:
            raise ValueError("Item or target count differs from the manifest")
        self.sha256 = record["sha256"]
        self.manifest_sha256 = file_hash(manifest_path)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        inputs, targets = self.pairs[index]
        return {"input_ids": inputs.clone(), "targets": targets.clone()}


class ThreeWayDataset(Dataset):
    """``size`` training items: passage-following examples, plain windows and prompt-only items.

    round(share * size) items are passage-following examples and round(prompt_share * size) are prompt-only
    items, both in whole seeded passes with the last pass cut short; the rest are plain windows drawn without
    replacement. Item positions: examples, then plain windows, then prompt-only items.
    """

    def __init__(self, plain, passage, prompt_only, *, size, share, prompt_share, seed):
        if not 0 < share < 1 or not 0 < prompt_share < 1 or share + prompt_share >= 1:
            raise ValueError("The two shares must be positive and leave room for plain windows")
        self.context_length = plain.context_length
        self.special_token_ids = plain.special_token_ids
        self.ignore_index = plain.ignore_index
        for other in (passage, prompt_only):
            if (other.context_length != self.context_length or other.special_token_ids != self.special_token_ids
                    or other.ignore_index != self.ignore_index):
                raise ValueError("The three kinds of item follow different contracts")
        self.split = "train"
        self.plain, self.passage, self.prompt_only = plain, passage, prompt_only
        generator = torch.Generator().manual_seed(seed)
        examples, prompts = round(share * size), round(prompt_share * size)
        windows = size - examples - prompts
        if size - examples > len(plain):
            raise ValueError("More plain windows asked for than the split holds")
        order = []
        while len(order) < examples:
            order += torch.randperm(len(passage), generator=generator).tolist()
        self.items = [(0, index) for index in order[:examples]]
        self.items += [(1, index) for index in torch.randperm(len(plain), generator=generator)[:windows].tolist()]
        order = []
        while len(order) < prompts:
            order += torch.randperm(len(prompt_only), generator=generator).tolist()
        self.items += [(2, index) for index in order[:prompts]]
        self.examples, self.windows, self.prompts = examples, windows, prompts

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        kind, position = self.items[index]
        return (self.passage, self.plain, self.prompt_only)[kind][position]
