"""Core knowledge arms: rule-based restatements, evaluation sentences kept out, exact counts per arm."""

import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest

from data.core_knowledge import (
    TAG,
    bracket_sentences,
    build,
    definition,
    lead_sentences,
    pack,
    permuted,
    sentences,
    variants,
)
from data.next_token_dataset import NextTokenDataset
from data.vi_tokenizer import SPECIAL_TOKENS, train_tokenizer

EINSTEIN = (
    "Albert Einstein (14 tháng 3 năm 1879 – 18 tháng 4 năm 1955) là một nhà vật lý lý thuyết người Đức, "
    "được công nhận là một trong những nhà vật lý vĩ đại nhất. Ông được biết đến với thuyết tương đối. "
    "J. R. Oppenheimer gọi ông là thiên tài. Ông nhận giải Nobel năm 1921."
)
HANOI = (
    "Hà Nội là thủ đô, thành phố trực thuộc trung ương và là một đô thị loại đặc biệt của Việt Nam. "
    "Hà Nội nằm bên sông Hồng. Nó có hơn tám triệu dân."
)
SOURCE = "Sông Đà là một con sông chảy qua Trung Quốc và miền bắc Việt Nam."


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path, rows):
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def article(article_id, title, paragraphs):
    return {"id": article_id, "url": f"u/{article_id}", "title": title, "text": "\n\n".join(paragraphs)}


class RestatementTests(unittest.TestCase):
    def test_sentences_do_not_break_after_initials_or_dotted_abbreviations(self):
        self.assertEqual(
            sentences("J. R. Oppenheimer gọi ông là thiên tài. Phim D.O.A. ra mắt. Hết."),
            ["J. R. Oppenheimer gọi ông là thiên tài.", "Phim D.O.A. ra mắt.", "Hết."],
        )

    def test_lead_stops_at_the_first_heading_and_at_four_sentences(self):
        text = "Một câu đầu đủ dài để giữ lại.\n\nHai. Ba. Bốn. Năm.\n\nTiểu sử\n\nSáu."
        self.assertEqual(lead_sentences(text), ["Một câu đầu đủ dài để giữ lại.", "Hai.", "Ba.", "Bốn."])
        self.assertEqual(lead_sentences("Câu một.\n\nLịch sử\n\nCâu hai."), ["Câu một."])
        self.assertEqual(lead_sentences("Câu một. Có các loại sau:\n\nLoại A."), ["Câu một."])

    def test_variants_of_a_person(self):
        found = variants("Albert Einstein", EINSTEIN)
        self.assertEqual(found["definition"], "Albert Einstein là một nhà vật lý lý thuyết người Đức.")
        self.assertEqual(
            found["brackets"], "Albert Einstein sinh ngày 14 tháng 3 năm 1879 và mất ngày 18 tháng 4 năm 1955."
        )
        self.assertIn("Albert Einstein được biết đến với thuyết tương đối.", found["full_name"])
        self.assertIn("J. R. Oppenheimer gọi ông là thiên tài.", found["full_name"])
        self.assertTrue(found["original"].startswith("Albert Einstein (14"))

    def test_definition_keeps_a_short_list_and_needs_the_subject_before_la(self):
        self.assertEqual(
            definition("Hà Nội", HANOI.split(". ")[0] + "."),
            "Hà Nội là thủ đô, thành phố trực thuộc trung ương và là một đô thị loại đặc biệt " "của Việt Nam.",
        )
        self.assertIsNone(definition("Danh sách thành phố", "Thành phố có dân số lớn nhất là Hà Nội."))
        self.assertEqual(
            definition(
                "Tần Thúc Bảo",
                "Tần Quỳnh (? - 638), tự Thúc Bảo là danh tướng nhà Đường " "dưới triều Đường Thái Tông.",
            ),
            "Tần Thúc Bảo là danh tướng nhà Đường dưới triều Đường Thái Tông.",
        )

    def test_brackets_become_sentences(self):
        self.assertEqual(
            bracket_sentences("Triệu Vô Tuất", "Triệu Vô Tuất (chữ Hán: 赵毋卹; ?-425 TCN) là vị tông chủ."),
            ["Tên chữ Hán của Triệu Vô Tuất là 赵毋卹.", "Triệu Vô Tuất mất năm 425 TCN."],
        )
        self.assertEqual(bracket_sentences("Ann", "Ann (sinh năm 1980) là ca sĩ."), ["Ann sinh năm 1980."])
        self.assertEqual(bracket_sentences("Ann", "Ann là ca sĩ (nhạc pop)."), [])
        self.assertEqual(bracket_sentences("Ann", "Ann (phát âm: an) là ca sĩ."), [])

    def test_permuted_keeps_the_first_sentence_and_all_others(self):
        lead = lead_sentences(HANOI)
        text = permuted("Hà Nội", lead, random.Random(3))
        self.assertTrue(text.startswith(lead[0]))
        self.assertEqual(
            sorted(sentences(text)[1:]), sorted(["Hà Nội nằm bên sông Hồng.", "Hà Nội có hơn tám triệu dân."])
        )
        self.assertIsNone(permuted("Hà Nội", lead[:2], random.Random(3)))

    def test_pack_groups_within_the_limit(self):
        self.assertEqual(pack(["aaaa", "bbb", "cc", "dddddddddd"], limit=8), [["aaaa", "bbb"], ["cc"], ["dddddddddd"]])


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        base = self.root / "outputs/base"
        (base / "splits").mkdir(parents=True)
        (base / "tok").mkdir()
        self.train = [
            article("1", "Albert Einstein", [EINSTEIN, "Tiểu sử", "Einstein sinh ra ở Ulm và lớn lên ở München."]),
            article("2", "Hà Nội", [HANOI, "Lịch sử", "Thăng Long là tên cũ của thành phố này."]),
            article("3", "Sông Đà", [SOURCE, "Sông dài khoảng chín trăm ki lô mét và có nhiều đập thủy điện."]),
            article(
                "4",
                "Vật lý",
                [
                    "Vật lý là môn khoa học về vật chất. Albert Einstein đã thay đổi vật lý hiện đại "
                    "bằng thuyết tương đối của mình.",
                    "Nhiều nhà khoa học sống ở Hà Nội.",
                ],
            ),
            article(
                "5",
                "Thủy điện Hòa Bình",
                ["Thủy điện Hòa Bình là nhà máy thủy điện xây trên Sông Đà ở tỉnh " "Hòa Bình."],
            ),
            article("6", "Paris (thần thoại)", ["Paris là một nhân vật trong thần thoại Hy Lạp, con của vua Priam."]),
        ]
        write_jsonl(base / "splits/train.jsonl", self.train)
        write_jsonl(base / "splits/val.jsonl", [article("9", "Huế", ["Huế là một thành phố ở miền Trung."])])
        tokenizer = train_tokenizer([a["text"] for a in self.train] + [TAG])
        (base / "tok/tokenizer.json").write_text(tokenizer.to_str(), encoding="utf-8")
        files = {
            name: {
                "file": f"outputs/base/splits/{name}.jsonl",
                "sha256": sha(base / f"splits/{name}.jsonl"),
                "articles": 6 if name == "train" else 1,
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
        self.evals = []
        for name, rows in (
            (
                "eval-a",
                [
                    {
                        "id": "c-1",
                        "split": "test",
                        "source": {"article_id": "3", "title": "Sông Đà", "url": "u", "sentence": SOURCE},
                    }
                ],
            ),
            ("eval-b", []),
        ):
            directory = self.root / name
            directory.mkdir()
            write_jsonl(directory / "cloze.jsonl", rows)
            write_jsonl(directory / "prompts.jsonl", [])
            self.evals.append(directory)
        self.popularity = self.root / "popularity.jsonl"
        write_jsonl(
            self.popularity,
            [
                {"id": "1", "title": "Albert Einstein", "popularity": 90, "ambiguous": False},
                {"id": "2", "title": "Hà Nội", "popularity": 80, "ambiguous": False},
                {"id": "3", "title": "Sông Đà", "popularity": 70, "ambiguous": False},
                {"id": "4", "title": "Vật lý", "popularity": 0, "ambiguous": False},
                {"id": "5", "title": "Thủy điện Hòa Bình", "popularity": 3, "ambiguous": False},
                {"id": "6", "title": "Paris (thần thoại)", "popularity": 900, "ambiguous": True},
            ],
        )

    def run_build(self, output):
        return build(
            "outputs/base/manifest-256.json",
            Path(output),
            eval_dirs=self.evals,
            popularity_path=self.popularity,
            root=self.root,
            core_count=3,
            mention_count=2,
            share=0.5,
        )

    def rows(self, path):
        return [json.loads(line) for line in (self.root / path).read_text(encoding="utf-8").splitlines()]

    def test_arms_load_with_exact_counts_and_without_the_evaluation_sentence(self):
        summary = self.run_build("outputs/core")
        out = self.root / "outputs/core"
        core = self.rows("outputs/core/core.jsonl")
        self.assertEqual([c["title"] for c in core], ["Albert Einstein", "Hà Nội", "Sông Đà"])
        for arm in "GRA":
            dataset = NextTokenDataset("train", self.root, manifest_path=f"outputs/core/arm-{arm}/manifest-256.json")
            self.assertGreater(len(dataset), 0)
            text = (out / f"arm-{arm}/splits/train.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("con sông chảy qua Trung Quốc", text)
            self.assertIn("đập thủy điện", text)
            manifest = json.loads((out / f"arm-{arm}/manifest-256.json").read_text(encoding="utf-8"))
            self.assertEqual(
                sha(self.root / manifest["split"]["files"]["val"]["file"]),
                self.manifest["split"]["files"]["val"]["sha256"],
            )
        self.assertEqual(summary["decontamination"]["paragraphs_removed"], 1)
        train = {arm: summary["arms"][arm]["train"] for arm in "GRA"}
        self.assertEqual(train["G"]["core_targets"], 0)
        self.assertGreaterEqual(train["A"]["core_targets"], train["G"]["general_targets"])
        self.assertGreaterEqual(train["R"]["core_targets"], train["A"]["core_targets"])

    def test_core_paragraphs_are_tagged_and_mentions_come_from_other_articles(self):
        self.run_build("outputs/core")
        documents = [r for r in self.rows("outputs/core/arm-A/splits/train.jsonl") if r["id"].startswith("core-")]
        paragraphs = [p for d in documents for p in d["text"].split("\n")]
        self.assertTrue(all(p.startswith(TAG + " ") for p in paragraphs))
        self.assertIn(f"{TAG} Albert Einstein là một nhà vật lý lý thuyết người Đức.", paragraphs)
        self.assertIn(f"{TAG} Thủy điện Hòa Bình là nhà máy thủy điện xây trên Sông Đà ở tỉnh Hòa Bình.", paragraphs)
        self.assertTrue(any("Albert Einstein đã thay đổi vật lý" in p for p in paragraphs))
        self.assertFalse(any("Paris" in p for p in paragraphs))
        r_paragraphs = {
            p
            for r in self.rows("outputs/core/arm-R/splits/train.jsonl")
            if r["id"].startswith("core-")
            for p in r["text"].split("\n")
        }
        self.assertEqual(len(r_paragraphs), 3)

    def test_the_build_is_deterministic_and_never_overwrites(self):
        first = self.run_build("outputs/one")
        second = self.run_build("outputs/two")
        for arm in "GRA":
            self.assertEqual(first["arms"][arm]["train"]["sha256"], second["arms"][arm]["train"]["sha256"])
        with self.assertRaises(FileExistsError):
            self.run_build("outputs/one")


if __name__ == "__main__":
    unittest.main()
