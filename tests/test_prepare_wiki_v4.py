import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from data import prepare_wiki_v4 as v4

TOKENIZER = Path(os.environ.get("V3_TOKENIZER", "outputs/v3-expanded/tokenizer/tokenizer.json"))
WORKERS = "2" if "fork" in multiprocessing.get_all_start_methods() else "1"
WORDS = ("sông", "núi", "đồng", "biển", "rừng", "làng", "phố", "chợ", "đền", "hồ", "cầu", "ruộng")


def body(article_id, paragraphs=8, extra=None):
    """Distinct prose: a short lead, then paragraphs of 160+ characters that name the article id."""
    words = [WORDS[(int(article_id) + i) % len(WORDS)] for i in range(6)]
    parts = [f"Bài số {article_id} là một bài viết thử."]
    parts += [
        f"Đoạn thứ {n} của bài số {article_id} kể về {', '.join(words)} và những người sống quanh đó "
        f"qua nhiều thế hệ, với phong tục, lễ hội và nghề truyền thống riêng của vùng {article_id}."
        for n in range(paragraphs)
    ]
    return "\n\n".join(parts + ([extra] if extra else []))


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RankTests(unittest.TestCase):
    def test_order(self):
        rows = [
            {"id": "1", "vietnam": False, "stub": None, "popularity": 50},
            {"id": "2", "vietnam": True, "stub": None, "popularity": 0},
            {"id": "3", "vietnam": True, "stub": "commune", "popularity": 3},
            {"id": "4", "vietnam": False, "stub": "species", "popularity": 9},
        ]
        self.assertEqual([r["id"] for r in sorted(rows, key=v4.rank_key)], ["2", "1", "4", "3"])

    def test_drop_paragraphs(self):
        long = "x" * 170
        keys = {v4.digest(v4.normalized(long).encode())}
        text, removed = v4.drop_paragraphs(f"đầu\n\n{long}\n\ncuối", keys)
        self.assertEqual((text, removed), ("đầu\n\ncuối", 1))


class SelectTests(unittest.TestCase):
    def test_budget_and_stub_room(self):
        ranked = [{"id": str(i), "stub": "species" if i in (1, 2) else None} for i in range(5)]
        rows = [
            ({"id": str(i), "text": "a" * 100, "targets": 10}, {"held_out_paragraphs": 0, "eval_paragraphs": 0})
            for i in range(5)
        ]
        rows[3] = (None, {"held_out_paragraphs": 0, "eval_paragraphs": 1, "dropped": "too_short"})
        records = []
        chosen, counts, targets = v4.select(ranked, iter(rows), 30, 150, records)
        self.assertEqual([m["id"] for m, _ in chosen], ["0", "1", "4"])
        self.assertEqual((counts["stub_over_share"], counts["dropped_too_short"], targets), (1, 1, 30))
        self.assertEqual(records[0]["dropped"], "too_short")

    def test_trim_stubs(self):
        meta = {
            "a": {"part": "v3", "stub": None},
            "b": {"part": "new", "stub": "film", "rank": 1},
            "c": {"part": "new", "stub": "film", "rank": 2},
        }
        train = [{"id": "a", "text": "x" * 80}, {"id": "b", "text": "x" * 10}, {"id": "c", "text": "x" * 10}]
        self.assertEqual(v4.trim_stubs(train, meta, 0.12), {"c"})


class GroupTests(unittest.TestCase):
    def test_fixed_groups_stay_in_train(self):
        shared = "Một đoạn văn dài dùng chung giữa hai bài để kiểm tra việc gom nhóm, " * 3
        rows = [
            {"id": "1", "title": "A", "text": body("1", extra=shared)},
            {"id": "2", "title": "B", "text": body("2", extra=shared)},
        ]
        rows += [{"id": str(i), "title": f"T{i}", "text": body(str(i))} for i in range(3, 40)]
        rows.append({"id": "99", "title": "Z", "text": rows[5]["text"]})
        splits, info = v4.group_split(rows, {"1"}, 300)
        train_ids = {r["id"] for r in splits["train"]}
        self.assertTrue({"1", "2"} <= train_ids)
        self.assertTrue(splits["val_new"] and splits["test_new"])
        self.assertEqual(info["duplicate_texts"], 1)
        self.assertEqual(sum(len(p) for p in splits.values()), len(rows) - 1)


class EndToEndTests(unittest.TestCase):
    @unittest.skipUnless(TOKENIZER.exists(), "v3 tokenizer not present")
    def test_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            v3 = tmp / "v3"
            (v3 / "tok").mkdir(parents=True)
            shutil.copyfile(TOKENIZER, v3 / "tok/tokenizer.json")
            sentence = "Bài số 2 là một bài kiểm tra có câu dùng trong bộ đo bách khoa."
            train = [
                {"id": "1", "url": "u1", "title": "Một", "text": body("1")},
                {"id": "2", "url": "u2", "title": "Hai", "text": body("2", extra=sentence)},
                {"id": "3", "url": "u3", "title": "Ba", "text": body("3")},
            ]
            write_jsonl(v3 / "splits/train.jsonl", train)
            write_jsonl(v3 / "splits/val.jsonl", [{"id": "90", "url": "u", "title": "V", "text": body("90")}])
            write_jsonl(v3 / "splits/test.jsonl", [{"id": "91", "url": "u", "title": "T", "text": body("91")}])
            files = {
                n: {"file": f"splits/{n}.jsonl", "sha256": sha(v3 / f"splits/{n}.jsonl"), "articles": 1}
                for n in ("train", "val", "test")
            }
            tok = json.loads((v3 / "tok/tokenizer.json").read_text(encoding="utf-8"))
            special = {t["content"]: t["id"] for t in tok["added_tokens"]}
            manifest = {
                "source": {},
                "split": {"files": files},
                "tokenizer": {
                    "file": "tok/tokenizer.json",
                    "sha256": sha(v3 / "tok/tokenizer.json"),
                    "vocab_size": 8192,
                    "special_token_ids": special,
                },
            }
            (v3 / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            item = {"id": "e1", "source": {"sentence": sentence, "article_id": "3", "title": "Ba"}}
            write_jsonl(tmp / "eval/cloze.jsonl", [item])
            write_jsonl(tmp / "eval/prompts.jsonl", [])
            held = tmp / "held/core.jsonl"
            write_jsonl(held, [{"id": "80", "title": "C", "text": body("80")}])
            candidates = [
                ("10", False, None, 5),
                ("11", True, None, 0),
                ("12", False, "species", 7),
                ("13", False, "film", 1),
                ("14", False, None, 2),
            ]
            held_paragraph = body("80").split("\n\n")[1]
            texts = {"14": body("14", extra=held_paragraph)}
            write_jsonl(
                tmp / "scan/candidates.jsonl",
                [{"id": i, "url": f"u{i}", "title": f"Bài {i}", "text": texts.get(i, body(i))} for i, *_ in candidates],
            )
            inventory = [
                {"id": i, "title": f"Bài {i}", "vietnam": vn, "stub": stub, "status": "candidate"}
                for i, vn, stub, _ in candidates
            ]
            inventory += [
                {"id": i, "title": i, "vietnam": False, "stub": "film" if i == "1" else None, "status": "used"}
                for i in ("1", "2", "3")
            ]
            write_jsonl(tmp / "scan/inventory.jsonl", inventory)
            write_jsonl(tmp / "popularity.jsonl", [{"id": i, "popularity": p} for i, _, _, p in candidates])
            argv = [
                "prepare_wiki_v4",
                "--scan",
                str(tmp / "scan"),
                "--popularity",
                str(tmp / "popularity.jsonl"),
                "--v3-root",
                str(v3),
                "--v3-manifest",
                "manifest.json",
                "--eval",
                str(tmp / "eval"),
                "--held-out",
                str(held),
                "--target-tokens",
                "10000000",
                "--stub-share",
                "0.25",
                "--held-per-mille",
                "0",
                "--workers",
                WORKERS,
                "--out-root",
                str(tmp),
            ]
            for output, extra in (("out/v4", []), ("out/v4-drop", ["--drop-source-articles"])):
                with mock.patch.object(sys, "argv", argv + ["--output", output] + extra), mock.patch("sys.stdout"):
                    v4.main()
            out = tmp / "out/v4"
            manifest = json.loads((out / "manifest-256.json").read_text(encoding="utf-8"))
            split_files = manifest["split"]["files"]
            self.assertEqual(list(split_files), ["train", "val", "val_new", "test", "test_new"])
            for record in split_files.values():
                self.assertEqual(sha(tmp / record["file"]), record["sha256"])
            train_rows = [
                json.loads(l) for l in (tmp / split_files["train"]["file"]).read_text(encoding="utf-8").splitlines()
            ]
            ids = {r["id"] for r in train_rows}
            self.assertIn("3", ids)
            self.assertNotIn(sentence, next(r for r in train_rows if r["id"] == "2")["text"])
            self.assertNotIn(held_paragraph, next(r for r in train_rows if r["id"] == "14")["text"])
            selection = [json.loads(l) for l in (out / "selection.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in selection], ["11", "12", "10", "14", "13"])
            audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
            self.assertLessEqual(audit["composition"]["train"]["stub_share"], 0.25)
            self.assertEqual(audit["cleaning"]["dropped"], {})
            self.assertEqual(audit["cleaning"]["held_out_paragraphs_removed"], 1)
            self.assertEqual(audit["cleaning"]["eval_paragraphs_removed"], 1)
            self.assertTrue(audit["cleaning"]["stubs_trimmed_after_split"] >= 1)
            strict = json.loads((tmp / "out/v4-drop/audit.json").read_text(encoding="utf-8"))
            self.assertEqual(strict["cleaning"]["dropped"], {"v3:source_article": 1})


if __name__ == "__main__":
    unittest.main()
