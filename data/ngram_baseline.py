"""Sparse unigram and interpolated bigram over v1 next-token pairs."""

from collections import Counter
from dataclasses import dataclass
import gzip
import json
import math
import random


def count_pairs(loader, ignore_index):
    counts = Counter()
    for batch in loader:
        for inputs, targets in zip(batch["input_ids"].tolist(), batch["targets"].tolist()):
            counts.update((previous, target) for previous, target in zip(inputs, targets) if target != ignore_index)
    return counts


@dataclass
class NGram:
    vocab_size: int
    alpha: float
    k: float
    pairs: Counter

    def __post_init__(self):
        if self.vocab_size <= 0 or not (
            math.isfinite(self.alpha) and self.alpha > 0 and math.isfinite(self.k) and self.k > 0
        ):
            raise ValueError("Vocab size, alpha and k must be positive")
        self.histories = Counter()
        self.unigrams = Counter()
        for (previous, target), count in self.pairs.items():
            if not (0 <= previous < self.vocab_size and 0 <= target < self.vocab_size and count > 0):
                raise ValueError("Invalid count or token ID")
            self.histories[previous] += count
            self.unigrams[target] += count
        denominator = self.unigrams.total() + self.alpha * self.vocab_size
        self.unigram_probabilities = tuple(
            (self.unigrams[token] + self.alpha) / denominator for token in range(self.vocab_size)
        )

    def probability(self, previous, target):
        return (self.pairs[previous, target] + self.k * self.unigram_probabilities[target]) / (
            self.histories[previous] + self.k
        )

    def score(self, observed_pairs, *, order=2):
        if order not in (1, 2) or not observed_pairs:
            raise ValueError("Score requires observed pairs and order 1 or 2")
        if order == 1:
            total = math.fsum(
                -count * math.log(self.unigram_probabilities[y]) for (_, y), count in observed_pairs.items()
            )
        else:
            total = math.fsum(-count * math.log(self.probability(x, y)) for (x, y), count in observed_pairs.items())
        n = observed_pairs.total()
        mean = total / n
        return {"sum_nll": total, "n_scored_tokens": n, "mean_nll": mean, "perplexity": math.exp(mean)}

    def save(self, path, provenance):
        payload = {
            "vocab_size": self.vocab_size,
            "alpha": self.alpha,
            "k": self.k,
            "provenance": provenance,
            "counts": [[x, y, count] for (x, y), count in sorted(self.pairs.items())],
        }
        path.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), mtime=0))

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        counts = Counter({(x, y): count for x, y, count in payload["counts"]})
        return cls(payload["vocab_size"], payload["alpha"], payload["k"], counts), payload["provenance"]

    def generate(self, tokenizer, prompt, *, special_ids, seed, max_new_tokens):
        rng = random.Random(seed)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        bos, eos, pad = (special_ids[key] for key in ("<bos>", "<eos>", "<pad>"))
        if not set(prompt_ids).isdisjoint((bos, eos, pad)):
            raise ValueError("The prompt must be encoded as ordinary text")
        previous = prompt_ids[-1] if prompt_ids else bos
        generated = []
        stop = "max_new_tokens"
        for _ in range(max_new_tokens):
            weights = [self.probability(previous, token) for token in range(self.vocab_size)]
            weights[bos] = weights[pad] = 0.0
            previous = rng.choices(range(self.vocab_size), weights=weights, k=1)[0]
            if previous == eos:
                stop = "eos"
                break
            generated.append(previous)
        text = tokenizer.decode(prompt_ids + generated)
        normalized_prompt = tokenizer.decode(prompt_ids)
        if not text.startswith(normalized_prompt):
            raise ValueError("Decoded generation did not preserve its prompt")
        return {
            "prompt": prompt,
            "seed": seed,
            "stop": stop,
            "new_token_ids": generated,
            "continuation": text[len(normalized_prompt) :],
        }
