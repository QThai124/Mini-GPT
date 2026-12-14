"""Byte-level BPE configuration shared by the trial and v1 tokenizers."""

import hashlib
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

VOCAB_SIZE = 8_192
MIN_FREQUENCY = 2
SPECIAL_TOKENS = ("<bos>", "<eos>", "<pad>")


def train_tokenizer(texts):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.Replace("\r\n", "\n"),
            normalizers.Replace("\r", "\n"),
            normalizers.NFC(),
        ]
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=list(SPECIAL_TOKENS),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def load_text_tokenizer(path, *, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"Tokenizer does not match the recorded checksum: {path}")
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    # Encode literal spellings like <bos> as text. The caller inserts control IDs.
    tokenizer.encode_special_tokens = True
    return tokenizer


def encode_document(tokenizer, text, special_ids):
    token_ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not set(special_ids.values()).isdisjoint(token_ids):
        raise ValueError("Ordinary text produced a reserved token ID")
    if tokenizer.decode(token_ids) != tokenizer.normalizer.normalize_str(text):
        raise ValueError("Tokenizer failed to recover the normalized text")
    return [special_ids["<bos>"], *token_ids, special_ids["<eos>"]]
