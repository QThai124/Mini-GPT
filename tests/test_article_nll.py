"""Per-article NLL adds up to the split NLL, and the paired comparison reads it correctly."""

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from data.vi_tokenizer import encode_document, load_text_tokenizer
from evaluate.article_nll import article_sums, compare, split_record, window_articles
from evaluate.metrics import evaluate
from train.common import create_model

TOKENIZER = Path(__file__).resolve().parents[1] / "outputs/ngay-2/tokenizer-v1/tokenizer.json"
ROWS = [
    dict(id="one", text="Hôm nay trời đẹp, chúng tôi cùng đi học."),
    dict(id="two", text="Mẹ đang đọc sách trong thư viện."),
    dict(id="three", text="Sông Hồng chảy qua Hà Nội rồi đổ ra biển."),
]


def report(name, rows):
    return {
        "model": name,
        "metrics": {
            split: {"articles": [{"id": i, "targets": t, "sum_nll": s} for i, t, s in items]}
            for split, items in rows.items()
        },
    }


class ArticleNllTests(unittest.TestCase):
    def test_windows_belong_to_their_article(self):
        self.assertEqual(window_articles([6, 2, 9], 4), [0, 0, 1, 2, 2])

    def test_article_sums_add_up_to_the_split(self):
        tokenizer = load_text_tokenizer(TOKENIZER)
        ids = {name: tokenizer.token_to_id(name) for name in ("<bos>", "<eos>", "<pad>")}
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ROWS).encode()
        lengths = [len(encode_document(tokenizer, row["text"], ids)) for row in ROWS]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "val.jsonl").write_bytes(raw)
            manifest = dict(
                tokenizer=dict(
                    file=TOKENIZER.as_posix(),
                    sha256=hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
                    vocab_size=8192,
                    special_token_ids=ids,
                ),
                split=dict(
                    files=dict(
                        val=dict(
                            file="val.jsonl",
                            sha256=hashlib.sha256(raw).hexdigest(),
                            articles=3,
                            expected_targets_with_eos=sum(lengths) - 3,
                        )
                    )
                ),
                batch_contract=dict(context_length=4, target_ignore_index=-100),
            )
            (root / "m.json").write_text(json.dumps(manifest), encoding="utf-8")
            data = NextTokenDataset("val", root, manifest_path="m.json")
            self.assertEqual(data.article_lengths, lengths)
            cache = root / "cache"
            NextTokenDataset("val", root, manifest_path="m.json", token_cache_directory=cache)
            cached = NextTokenDataset("val", root, manifest_path="m.json", token_cache_directory=cache)
            self.assertTrue(cached.token_cache_hit)
            self.assertEqual(cached.article_lengths, lengths)

            torch.manual_seed(0)
            model = create_model(
                dict(
                    model_type="gpt",
                    vocab_size=8192,
                    context_length=8,
                    n_layer=1,
                    n_head=1,
                    n_embd=8,
                    dropout=0.0,
                    pad_token_id=2,
                )
            )
            owner = window_articles(data.article_lengths, data.context_length)
            sums, counts = article_sums(model, build_dataloader(data, batch_size=3), owner, data.article_count)
            whole = evaluate(model, build_dataloader(data, batch_size=3))
        self.assertEqual(counts, [n - 1 for n in lengths])
        self.assertAlmostEqual(math.fsum(sums), whole["sum_nll"], delta=1e-4 * whole["sum_nll"])
        record = split_record([row["id"] for row in ROWS], sums, counts)
        self.assertEqual([a["id"] for a in record["articles"]], ["one", "two", "three"])
        self.assertAlmostEqual(record["mean_nll"], whole["mean_nll"], places=5)

    def test_comparison_needs_the_same_articles(self):
        first = report("a", {"s": [("x", 10, 20.0), ("y", 10, 22.0)]})
        with self.assertRaises(ValueError):
            compare(first, report("b", {"s": [("x", 10, 20.0), ("z", 10, 22.0)]}), resamples=10)
        with self.assertRaises(ValueError):
            compare(first, report("b", {"s": [("x", 10, 20.0), ("y", 9, 22.0)]}), resamples=10)

    def test_comparison_reports_a_consistent_difference(self):
        first = report(
            "a", {"s": [(str(i), 10, 20.0 + i % 3) for i in range(30)], "t": [(str(i), 5, 10.0) for i in range(30)]}
        )
        second = report(
            "b",
            {
                "s": [(str(i), 10, 25.0 + i % 3) for i in range(30)],
                "t": [(str(i), 5, 10.0 + (1 if i % 2 else -1)) for i in range(30)],
            },
        )
        result = compare(first, second, resamples=500, seed=0)
        self.assertAlmostEqual(result["by_split"]["s"]["difference"], -0.5)
        self.assertEqual(result["by_split"]["s"]["verdict"], "first lower")
        self.assertAlmostEqual(result["by_split"]["s"]["ppl_ratio"], math.exp(-0.5))
        self.assertEqual(result["by_split"]["t"]["verdict"], "not clear")
        self.assertAlmostEqual(result["pooled"]["difference"], -150 / 450)
        self.assertEqual(result["pooled"]["verdict"], "first lower")


if __name__ == "__main__":
    unittest.main()
