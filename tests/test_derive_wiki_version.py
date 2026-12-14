"""A derived version changes only train: eval paragraphs leave, popular articles repeat, counts stay exact."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from data.derive_wiki_version import choose_repeated, derive
from data.next_token_dataset import NextTokenDataset
from data.vi_tokenizer import SPECIAL_TOKENS, train_tokenizer

SENTENCE = "Abraham Lincoln (12 tháng 2 năm 1809 – 15 tháng 4 năm 1865) là một chính khách và luật sư người Mỹ."
FILLER = "Ông là tổng thống thứ mười sáu của Hoa Kỳ, giữ chức từ năm 1861 đến khi bị ám sát vào năm 1865."


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path, rows):
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def article(article_id, title, paragraphs):
    return {"id": article_id, "url": f"u/{article_id}", "title": title, "text": "\n\n".join(paragraphs)}


class DeriveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        base = self.root / "outputs/base"
        (base / "splits").mkdir(parents=True)
        (base / "tok").mkdir()
        self.train = [
            article("1", "Abraham Lincoln", [SENTENCE, FILLER * 6]),
            article("2", "Hà Nội", ["Hà Nội là thủ đô của Việt Nam. " * 4]),
            article("3", "Sông Đà", ["Sông Đà là một con sông ở miền bắc Việt Nam. " * 3]),
            article("4", "Paris (thần thoại)", ["Paris là một nhân vật trong thần thoại Hy Lạp. " * 3]),
        ]
        write_jsonl(base / "splits/train.jsonl", self.train)
        write_jsonl(base / "splits/val.jsonl", [article("9", "Huế", ["Huế là một thành phố ở miền Trung."])])
        tokenizer = train_tokenizer([a["text"] for a in self.train])
        (base / "tok/tokenizer.json").write_text(tokenizer.to_str(), encoding="utf-8")
        files = {
            name: {
                "file": f"outputs/base/splits/{name}.jsonl",
                "sha256": sha(base / f"splits/{name}.jsonl"),
                "articles": 4 if name == "train" else 1,
            }
            for name in ("train", "val")
        }
        self.manifest = {
            "version": "base-c256",
            "source": {"name": "test"},
            "selection": {"rule": "test"},
            "split": {"seed": 1, "files": files, "audit": "audit.json", "selection": "selection.jsonl"},
            "tokenizer": {
                "file": "outputs/base/tok/tokenizer.json",
                "sha256": sha(base / "tok/tokenizer.json"),
                "vocab_size": tokenizer.get_vocab_size(),
                "special_token_ids": {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS},
            },
            "batch_contract": {"context_length": 256, "target_ignore_index": -100, "padding_side": "right"},
        }
        (base / "manifest-256.json").write_text(json.dumps(self.manifest, ensure_ascii=False), encoding="utf-8")
        self.eval = self.root / "eval"
        self.eval.mkdir()
        write_jsonl(
            self.eval / "cloze.jsonl",
            [
                {
                    "id": "nationality-1",
                    "split": "test",
                    "source": {"article_id": "1", "title": "Abraham Lincoln", "url": "u", "sentence": SENTENCE},
                }
            ],
        )
        write_jsonl(self.eval / "prompts.jsonl", [])
        self.popularity = self.root / "popularity.jsonl"
        write_jsonl(
            self.popularity,
            [
                {"id": "1", "title": "Abraham Lincoln", "popularity": 50, "ambiguous": False},
                {"id": "2", "title": "Hà Nội", "popularity": 10, "ambiguous": False},
                {"id": "3", "title": "Sông Đà", "popularity": 0, "ambiguous": False},
                {"id": "4", "title": "Paris (thần thoại)", "popularity": 900, "ambiguous": True},
            ],
        )

    def test_decontaminated_and_repeated_version_loads_with_exact_counts(self):
        summary = derive(
            "outputs/base/manifest-256.json",
            Path("outputs/derived"),
            root=self.root,
            eval_dir=self.eval,
            popularity_path=self.popularity,
            repeat=3,
            repeat_share=0.3,
        )
        out = self.root / "outputs/derived"
        rows = [json.loads(line) for line in (out / "splits/train.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["id"] for r in rows], ["1", "1", "1", "2", "3", "4"])
        self.assertNotIn("Abraham Lincoln (12", rows[0]["text"])
        self.assertIn("tổng thống thứ mười sáu", rows[0]["text"])
        self.assertEqual(summary["decontamination"]["paragraphs_removed"], 1)
        self.assertEqual(summary["changes"]["repeat"]["articles"], 1)
        manifest = json.loads((out / "manifest-256.json").read_text(encoding="utf-8"))
        train = manifest["split"]["files"]["train"]
        self.assertEqual((train["articles"], train["unique_articles"]), (6, 4))
        self.assertEqual(manifest["split"]["files"]["val"]["sha256"], self.manifest["split"]["files"]["val"]["sha256"])
        self.assertEqual(sha(out / "splits/val.jsonl"), self.manifest["split"]["files"]["val"]["sha256"])
        self.assertEqual(manifest["selection"]["derived_from"]["manifest"], "outputs/base/manifest-256.json")
        dataset = NextTokenDataset("train", self.root, manifest_path="outputs/derived/manifest-256.json")
        self.assertEqual(dataset.target_count, train["expected_targets_with_eos"])
        repeated = [json.loads(line) for line in (out / "repeated.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["id"], r["copies"]) for r in repeated], [("1", 3)])
        with self.assertRaises(FileExistsError):
            derive("outputs/base/manifest-256.json", Path("outputs/derived"), root=self.root, eval_dir=self.eval)

    def test_plain_derivation_keeps_every_article_once(self):
        summary = derive("outputs/base/manifest-256.json", Path("outputs/plain"), root=self.root)
        self.assertIsNone(summary["changes"]["repeat"])
        self.assertIsNone(summary["changes"]["eval_decontamination"])
        out = self.root / "outputs/plain"
        self.assertEqual(
            (out / "splits/train.jsonl").read_bytes(), (self.root / "outputs/base/splits/train.jsonl").read_bytes()
        )
        self.assertEqual((out / "repeated.jsonl").read_text(encoding="utf-8"), "")

    def test_choose_repeated_rules(self):
        rows = [{"id": str(i), "text": "x" * 10} for i in range(5)]
        scores = {"0": 5, "1": 9, "2": 9, "3": 0, "4": 7}
        popularity = {i: {"popularity": p, "ambiguous": False} for i, p in scores.items()}
        tied = sorted(["1", "2"], key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        self.assertEqual(choose_repeated(rows, popularity, 0.3), tied)
        self.assertEqual(choose_repeated(rows, popularity, 0.5), tied + ["4"])
        self.assertEqual(choose_repeated(rows, popularity, 1.0), tied + ["4", "0"])
        self.assertEqual(choose_repeated(rows, popularity, 0.0), [])
        del popularity["3"]
        with self.assertRaises(ValueError):
            choose_repeated(rows, popularity, 0.3)

    def test_bad_arguments_are_refused(self):
        with self.assertRaises(ValueError):
            derive("outputs/base/manifest-256.json", Path("outputs/x"), root=self.root, repeat=3)
        with self.assertRaises(ValueError):
            derive(
                "outputs/base/manifest-256.json",
                Path("outputs/y"),
                root=self.root,
                popularity_path=self.popularity,
                repeat=1,
                repeat_share=0.2,
            )


if __name__ == "__main__":
    unittest.main()
