"""Document-local next-token windows for the frozen Vietnamese corpus."""

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .vi_tokenizer import SPECIAL_TOKENS, encode_document, load_text_tokenizer


class NextTokenDataset(Dataset):
    """Load one v1 split and return unpadded input/target tensor pairs."""

    def __init__(self, split, project_root="."):
        root = Path(project_root)
        manifest_path = root / "outputs/ngay-2/manifest-v1.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        split_records = manifest["split"]["files"]
        if split not in split_records:
            raise ValueError(f"Unknown split {split!r}. Use one of: {', '.join(split_records)}")
        self.split = split
        record = split_records[split]
        split_path = root / record["file"]
        raw = split_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"Split file does not match the v1 manifest: {split_path}")

        config = manifest["tokenizer"]
        tokenizer = load_text_tokenizer(root / config["file"], expected_sha256=config["sha256"])
        self.vocab_size = tokenizer.get_vocab_size()
        self.special_token_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
        if self.vocab_size != config["vocab_size"] or self.special_token_ids != config["special_token_ids"]:
            raise ValueError("Tokenizer vocabulary or special token IDs differ from the v1 manifest")
        self.context_length = manifest["batch_contract"]["context_length"]
        self.ignore_index = manifest["batch_contract"]["target_ignore_index"]
        if not isinstance(self.context_length, int) or self.context_length < 1:
            raise ValueError("The manifest context length must be a positive integer")

        documents = []
        self._windows = []
        offset = 0
        for line in raw.splitlines():
            article = json.loads(line)
            try:
                ids = encode_document(tokenizer, article["text"], self.special_token_ids)
            except ValueError as exc:
                raise ValueError(f"Could not encode article {article['id']} in {split}") from exc
            documents.append(torch.tensor(ids, dtype=torch.long))
            for start in range(0, len(ids) - 1, self.context_length):
                end = min(start + self.context_length + 1, len(ids))
                self._windows.append((offset + start, offset + end))
            offset += len(ids)

        self.article_count = len(documents)
        self.target_count = offset - self.article_count
        if (not documents or self.article_count != record["articles"]
                or self.target_count != record["expected_targets_with_eos"]):
            raise ValueError(f"Article or target count differs from the v1 manifest for {split}")
        self._token_ids = torch.cat(documents)

    def __len__(self):
        return len(self._windows)

    def __getitem__(self, index):
        start, end = self._windows[index]
        window = self._token_ids[start:end]
        return {"input_ids": window[:-1].clone(), "targets": window[1:].clone()}
