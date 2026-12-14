"""Cloze scoring uses exact candidate log-probabilities; continuation checks are explicit."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from evaluate.wiki_eval import (
    calibrated_scores,
    choice_logprobs,
    continuation_checks,
    greedy_answer,
    off_template,
    repeated_ngram_ratio,
    score_item,
    starts_with_answer,
    summarize_cloze,
    summarize_continuations,
)
from inference.engine import InferenceEngine
from scripts.export_model import export_model
from train.checkpoint import save_checkpoint
from train.common import create_model, data_provenance

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("outputs/v2-grouped/manifest.json")


class ClozeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        config = {
            "model_type": "gpt",
            "vocab_size": 8192,
            "context_length": 128,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "dropout": 0.0,
            "pad_token_id": 2,
        }
        save_checkpoint(
            root / "model.pt",
            {
                "model": create_model(config).state_dict(),
                "model_config": config,
                "provenance": data_provenance(ROOT, MANIFEST),
                "state": {"step": 1},
            },
        )
        export_model(root / "model.pt", MANIFEST, root / "bundle", root=ROOT)
        engine = InferenceEngine(root / "bundle", use_kv_cache=False)
        cls.model, cls.tokenizer = engine.model, engine.tokenizer
        cls.special = engine.manifest["tokenizer"]["special_token_ids"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_scores_equal_sum_of_token_log_probabilities(self):
        prompt, candidate = "Paris là thủ đô của", " Pháp"
        ids = [0, *self.tokenizer.encode(prompt + candidate, add_special_tokens=False).ids]
        start = 1 + len(self.tokenizer.encode(prompt, add_special_tokens=False).ids)
        with torch.no_grad():
            log_probs = torch.log_softmax(self.model(torch.tensor([ids]))[0].float(), -1)
        expected = sum(float(log_probs[i - 1, ids[i]]) for i in range(start, len(ids)))
        [score] = choice_logprobs(self.model, self.tokenizer, prompt, [candidate], special_ids=self.special)
        self.assertAlmostEqual(score["logprob"], expected, places=5)
        self.assertEqual(score["tokens"], len(ids) - start)
        self.assertLess(score["logprob"], 0)

    def test_scripted_model_picks_its_continuation(self):
        target = self.tokenizer.encode(" Pháp", add_special_tokens=False).ids
        model = self.model

        class Scripted(torch.nn.Module):
            config = model.config

            def forward(self, x):
                logits = torch.zeros(*x.shape, 8192)
                logits[..., target[0]] = 20
                return logits

        item = {"id": "c1", "relation": "capital", "answer_index": 2}
        candidates = [" Đức", " Ý", " Pháp", " Anh", " Nga"]
        scores = choice_logprobs(
            Scripted(), self.tokenizer, "Paris là thủ đô của", candidates, special_ids=self.special
        )
        result = score_item(item, scores)
        self.assertTrue(result["correct"])
        self.assertEqual(result["rank"], 1)

    def test_candidates_must_start_at_a_word_boundary(self):
        for bad in ("Pháp", " Pháp ", ""):
            with self.assertRaises(ValueError):
                choice_logprobs(self.model, self.tokenizer, "Paris là thủ đô của", [bad], special_ids=self.special)

    def test_ties_count_against_gold_and_summary(self):
        scores = [{"logprob": -1.0, "tokens": 1}, {"logprob": -1.0, "tokens": 2}, {"logprob": -3.0, "tokens": 1}]
        tied = score_item({"id": "a", "relation": "r", "answer_index": 0}, scores)
        self.assertEqual((tied["rank"], tied["correct"], tied["correct_per_token"]), (2, False, False))
        best = score_item(
            {"id": "b", "relation": "r", "answer_index": 1},
            [{"logprob": -2.0, "tokens": 1}, {"logprob": -1.5, "tokens": 3}, {"logprob": -9, "tokens": 1}],
        )
        self.assertTrue(best["correct"])
        summary = summarize_cloze([tied, best])
        self.assertEqual(summary["all"]["accuracy"], 0.5)
        self.assertAlmostEqual(summary["all"]["mean_reciprocal_rank"], 0.75)
        self.assertEqual(summary["per_item"], {"a": 0.0, "b": 1.0})
        self.assertAlmostEqual(summary["all"]["chance"], 1 / 3)
        # Chance follows each item's own candidate count (blocks of four and of five).
        four = score_item({"id": "c", "relation": "s", "answer_index": 0}, [{"logprob": -1.0, "tokens": 1}] * 4)
        mixed = summarize_cloze([tied, four])
        self.assertAlmostEqual(mixed["all"]["chance"], (1 / 3 + 1 / 4) / 2)
        self.assertAlmostEqual(mixed["by_relation"]["s"]["chance"], 1 / 4)

    def test_a_subject_blind_scorer_is_right_once_per_block(self):
        # The block design: every item of a block offers the same answers, each the gold answer once.
        prior = [{"logprob": -float(i), "tokens": 1} for i in range(5)]  # always prefers " Pháp"
        results = [score_item({"id": str(k), "relation": "capital", "answer_index": k}, prior) for k in range(5)]
        self.assertEqual(sum(r["correct"] for r in results), 1)
        self.assertEqual(summarize_cloze(results)["all"]["accuracy"], summarize_cloze(results)["all"]["chance"])

    def test_calibration_removes_the_answer_prior(self):
        item = {"id": "c", "relation": "capital", "answer_index": 1}
        # A frequent distractor wins on raw scores; the subject raised only the gold answer.
        raw = [{"logprob": -1.0, "tokens": 1}, {"logprob": -2.0, "tokens": 1}, {"logprob": -6.0, "tokens": 2}]
        prior = [{"logprob": -1.2, "tokens": 1}, {"logprob": -4.0, "tokens": 1}, {"logprob": -6.0, "tokens": 2}]
        self.assertFalse(score_item(item, raw)["correct"])
        self.assertTrue(score_item(item, calibrated_scores(raw, prior))["correct"])
        # No subject information at all: every calibrated score is 0 and the tie goes against gold.
        self.assertEqual(score_item(item, calibrated_scores(prior, prior))["rank"], 3)
        with self.assertRaises(ValueError):
            calibrated_scores(raw, prior[:2])

    def test_run_cloze_reports_three_scorings(self):
        from scripts.analysis.wiki_eval import run_cloze

        engine = SimpleNamespace(
            model=self.model,
            tokenizer=self.tokenizer,
            device="cpu",
            manifest={"tokenizer": {"special_token_ids": self.special}, "batch_contract": {"context_length": 128}},
            info={"name": "tiny", "files": {"model.pt": "w", "tokenizer.json": "t"}},
        )
        row = {
            "id": "c1",
            "relation": "capital",
            "split": "dev",
            "prompt": "Paris là thủ đô của",
            "prior_prompt": "Thành phố này là thủ đô của",
            "candidates": [" Đức", " Pháp", " Ý"],
            "answer_index": 1,
            "answer": " Pháp",
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "items.jsonl"
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            args = SimpleNamespace(items=path, split="dev", open_test=False, limit=None)
            report = run_cloze(args, engine)
        raw = choice_logprobs(self.model, self.tokenizer, row["prompt"], row["candidates"], special_ids=self.special)
        prior = choice_logprobs(
            self.model, self.tokenizer, row["prior_prompt"], row["candidates"], special_ids=self.special
        )
        self.assertEqual(set(report["summary"]), {"raw", "prior_only", "calibrated"})
        for name, expected in (("raw", raw), ("prior_only", prior), ("calibrated", calibrated_scores(raw, prior))):
            [result] = report["results"][name]
            self.assertEqual(result["scores"], expected)
            self.assertEqual(report["summary"][name]["all"]["chance"], 1 / 3)
        self.assertIn("greedy_top1", report["summary"]["raw"]["all"])
        self.assertNotIn("greedy_top1", report["summary"]["prior_only"]["all"])

    def test_greedy_answer_needs_the_whole_answer_first(self):
        self.assertTrue(starts_with_answer(" Ba Lan, một quốc gia", " Ba Lan"))
        self.assertTrue(starts_with_answer(" Ba Lan", " Ba Lan"))
        self.assertFalse(starts_with_answer(" Ba Lanh", " Ba Lan"))
        self.assertFalse(starts_with_answer(" Đức", " Ba Lan"))
        target = self.tokenizer.encode(" Pháp", add_special_tokens=False).ids
        model = self.model

        class Scripted(torch.nn.Module):
            config = model.config

            def forward(self, x):
                logits = torch.zeros(*x.shape, 8192)
                logits[..., target[0]] = 20
                return logits

        found = greedy_answer(
            Scripted(), self.tokenizer, "Paris là thủ đô của", " Pháp", special_ids=self.special, context_length=128
        )
        self.assertTrue(found["greedy_correct"], found)
        missed = greedy_answer(
            Scripted(), self.tokenizer, "Paris là thủ đô của", " Đức", special_ids=self.special, context_length=128
        )
        self.assertFalse(missed["greedy_correct"])


class ContinuationCheckTests(unittest.TestCase):
    def test_off_template_reads_the_first_sentence_only(self):
        # The pattern needs "là", which belongs to the prompt; see continuation_checks.
        self.assertEqual(off_template(" một xã thuộc huyện Ba Vì. Xã có diện tích lớn.", "city"), [])
        self.assertEqual(off_template("Hà Nội là một xã thuộc huyện Ba Vì.", "city"), ["commune"])
        self.assertEqual(off_template("Einstein là một loài bướm thuộc họ Noctuidae.", "person"), ["species"])
        self.assertEqual(off_template("Paris là một đô thị ở Pháp.", "city"), [])
        self.assertEqual(off_template("Pháp là một đô thị ở tỉnh Torino.", "country"), ["comune"])
        self.assertEqual(off_template("Trái Đất là hành tinh. Nó là một tiểu hành tinh.", "science"), [])
        self.assertEqual(off_template("Ceres là một tiểu hành tinh ở vành đai chính.", "science"), ["asteroid"])
        self.assertEqual(off_template("Ông là nhà vật lý người Đức, nổi tiếng với thuyết tương đối.", "person"), [])
        # Province, county or state openings, and "thành phố" for anything but a city.
        self.assertEqual(off_template("Bắc Kinh là một tỉnh thuộc tỉnh Bắc Ninh.", "city"), ["region"])
        self.assertEqual(off_template("Đan Mạch là một quận thuộc tiểu bang Illinois.", "country"), ["region"])
        self.assertEqual(off_template("Bắc Mỹ là một khu vực hành chính của tiểu bang.", "science"), ["region"])
        self.assertEqual(off_template("Nhà Nguyễn là một thành phố có diện tích 7.547 ha.", "history"), ["city"])
        self.assertEqual(off_template("Bắc Kinh là một thành phố lớn ở Trung Quốc.", "city"), [])
        self.assertEqual(off_template("Vinh là tỉnh lỵ của tỉnh Nghệ An.", "city"), [])

    def test_film_openings_are_their_own_type(self):
        # "bộ" names a taxonomic order only before a group of living things.
        self.assertEqual(off_template("Novak Djokovic là một bộ phim truyền hình Hàn Quốc.", "person"), ["film"])
        self.assertEqual(off_template("Mozart là một bộ cá vây tia.", "person"), ["species"])
        self.assertEqual(off_template("Bộ Giáo dục là một bộ cấp nội các.", "history"), [])
        self.assertEqual(off_template("Kashrut là một bộ luật tôn giáo.", "culture"), [])
        # A type that is the subject's own kind is not off-template, for that subject only.
        self.assertEqual(off_template("Trở về Trái Đất là một bộ phim Mỹ.", "culture", "bộ phim"), [])
        self.assertEqual(off_template("Đạo Cao Đài là một bộ phim Hàn Quốc.", "culture", "tôn giáo"), ["film"])
        self.assertEqual(
            continuation_checks("Ceres là", " một tiểu hành tinh.", "science", "tiểu hành tinh")["off_template"], []
        )

    def test_repetition_and_summary(self):
        self.assertEqual(repeated_ngram_ratio("a b c d a b c d"), 1 / 5)
        self.assertEqual(repeated_ngram_ratio("một hai ba"), 0.0)
        rows = [
            continuation_checks("Hà Nội là", " một xã thuộc huyện.", "city"),
            continuation_checks("Hà Nội là", " thủ đô của Việt Nam�.", "city"),
        ]
        summary = summarize_continuations(rows)
        self.assertEqual(summary["off_template_rate"], 0.5)
        self.assertEqual(summary["outputs_with_replacement_characters"], 1)
        self.assertIsNone(summary["kind_hit_rate"])

    def test_kind_hit_reads_the_first_sentence(self):
        check = lambda continuation, kind: continuation_checks("Simona Halep là", continuation, "person", kind)
        self.assertTrue(check(" một Vận động viên quần vợt.", "vận động viên")["kind_hit"])
        self.assertFalse(check(" một ca sĩ. Bà cũng là vận động viên.", "vận động viên")["kind_hit"])
        self.assertIsNone(check(" một ca sĩ.", "khác")["kind_hit"])
        self.assertIsNone(check(" một ca sĩ.", None)["kind_hit"])
        rows = [
            check(" một vận động viên.", "vận động viên"),
            check(" một ca sĩ.", "vận động viên"),
            check(" một ca sĩ <ref>.", "khác"),
        ]
        summary = summarize_continuations(rows)
        self.assertEqual((summary["outputs_with_kind"], summary["kind_hit_rate"]), (2, 0.5))
        self.assertEqual(rows[2]["junk_symbols"], 2)
        self.assertEqual(summary["outputs_with_junk_symbols"], 1)


class ScriptTests(unittest.TestCase):
    def test_test_split_needs_open_test(self):
        from scripts.analysis.wiki_eval import load_rows

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            path.write_text('{"split": "dev", "id": "a"}\n{"split": "test", "id": "b"}\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                load_rows(path, "test", False)
            self.assertEqual([r["id"] for r in load_rows(path, "test", True)], ["b"])
            self.assertEqual([r["id"] for r in load_rows(path, "dev", False)], ["a"])

    def test_profiles_are_the_demo_settings(self):
        from scripts.analysis.wiki_eval import profiles

        p = profiles(256)
        greedy = p["greedy"]
        self.assertEqual(
            (
                greedy.greedy,
                greedy.top_k,
                greedy.top_p,
                greedy.repetition_penalty,
                greedy.no_repeat_ngram_size,
                greedy.valid_utf8,
            ),
            (True, 0, 1.0, 1.0, 0, False),
        )
        for name, seed in (("seed42", 42), ("seed43", 43)):
            c = p[name]
            self.assertEqual(
                (
                    c.greedy,
                    c.temperature,
                    c.top_k,
                    c.top_p,
                    c.repetition_penalty,
                    c.no_repeat_ngram_size,
                    c.valid_utf8,
                    c.seed,
                ),
                (False, 0.8, 40, 0.9, 1.15, 3, True, seed),
            )
        for c in p.values():
            self.assertEqual(
                (c.max_new_tokens, c.context_length, c.heal_trailing_space, c.stop_at_sentence_end),
                (48, 256, True, True),
            )

    def test_subset_keeps_listed_ids_in_file_order(self):
        from scripts.analysis.wiki_eval import select_subset

        rows = [{"id": name} for name in "abcd"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "halves.json"
            path.write_text('{"A": ["c", "a"], "B": ["b", "x"], "C": ["a", "a"]}', encoding="utf-8")
            chosen, subset = select_subset(rows, path, "A")
            self.assertEqual([r["id"] for r in chosen], ["a", "c"])
            self.assertEqual((subset["key"], subset["rows"]), ("A", 2))
            for key in ("B", "C"):
                with self.assertRaises(SystemExit):
                    select_subset(rows, path, key)

    def test_custom_profiles_keep_the_fixed_settings(self):
        from scripts.analysis.wiki_eval import custom_profiles

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grid.json"
            path.write_text('{"cool": {"temperature": 0.3, "top_k": 10, "seed": 7}}', encoding="utf-8")
            cool = custom_profiles(path, 256)["cool"]
            self.assertEqual(
                (cool.temperature, cool.top_k, cool.seed, cool.max_new_tokens, cool.stop_at_sentence_end),
                (0.3, 10, 7, 48, True),
            )
            path.write_text('{"long": {"max_new_tokens": 200}}', encoding="utf-8")
            with self.assertRaises(SystemExit):
                custom_profiles(path, 256)


class CompareTests(unittest.TestCase):
    @staticmethod
    def cloze(bundle, correct):
        items = [{"id": f"i{n}", "block": f"b{n // 2}"} for n in range(len(correct))]
        results = [{"id": f"i{n}", "correct": c, "greedy_correct": False} for n, c in enumerate(correct)]
        return {
            "task": "cloze",
            "bundle": bundle,
            "data_sha256": "d",
            "split": "dev",
            "limit": None,
            "items": items,
            "results": {"raw": results, "prior_only": results, "calibrated": results},
        }

    def test_cloze_difference_by_item_and_block(self):
        from evaluate.wiki_eval import compare_reports

        better = self.cloze("new", [True] * 8)
        worse = self.cloze("old", [False] * 8)
        result = compare_reports(better, worse)
        self.assertEqual(result["accuracy_by_item"]["difference"], 1.0)
        self.assertEqual(result["accuracy_by_block"]["keys"], 4)
        self.assertEqual(result["verdict"], "first higher")
        self.assertEqual(compare_reports(worse, better)["verdict"], "first lower")
        self.assertEqual(compare_reports(better, better)["verdict"], "no clear difference")
        with self.assertRaises(ValueError):
            compare_reports(better, {**worse, "split": "test"})
        with self.assertRaises(ValueError):
            compare_reports(better, {**worse, "limit": 4})

    def test_generate_compares_off_template_by_prompt(self):
        from evaluate.wiki_eval import compare_reports

        def report(flags):
            outputs = [
                {"id": f"p{n // 2}", "profile": ("greedy", "seed42")[n % 2], "off_template": ["commune"] if f else []}
                for n, f in enumerate(flags)
            ]
            return {
                "task": "generate",
                "bundle": "m",
                "data_sha256": "d",
                "split": "dev",
                "limit": None,
                "profiles": {"greedy": {}, "seed42": {}},
                "outputs": outputs,
            }

        result = compare_reports(report([1, 0, 1, 0]), report([0, 0, 0, 0]))
        self.assertEqual(result["off_template_by_prompt"]["difference"], 0.5)
        self.assertEqual(result["off_template_by_prompt"]["keys"], 2)
        # Models with different context lengths are compared; other decoding settings must match.
        short, long = report([0, 0, 0, 0]), report([0, 0, 0, 0])
        short["profiles"] = {"greedy": {"context_length": 128}, "seed42": {"context_length": 128}}
        long["profiles"] = {"greedy": {"context_length": 256}, "seed42": {"context_length": 256}}
        self.assertEqual(compare_reports(short, long)["verdict"], "no clear difference")
        # A report written before a setting existed has that setting's default.
        long["profiles"]["seed42"]["subject_contrast"] = 0.0
        self.assertEqual(compare_reports(short, long)["verdict"], "no clear difference")
        long["profiles"]["seed42"]["subject_contrast"] = 1.0
        with self.assertRaises(ValueError):
            compare_reports(short, long)
        long["profiles"]["seed42"] = {"context_length": 256, "temperature": 0.5}
        with self.assertRaises(ValueError):
            compare_reports(short, long)
        half = {"file": "h.json", "sha256": "s", "key": "A", "rows": 2}
        with self.assertRaises(ValueError):
            compare_reports({**report([0, 0, 0, 0]), "subset": half}, report([0, 0, 0, 0]))
        self.assertEqual(
            compare_reports(
                {**report([0, 0, 0, 0]), "subset": half},
                {**report([0, 0, 0, 0]), "subset": {**half, "file": "./h.json"}},
            )["verdict"],
            "no clear difference",
        )

    def test_generate_compares_repetition_and_kind_hit_when_recorded(self):
        from evaluate.wiki_eval import compare_reports

        def report(hits, ratio):
            outputs = [
                {"id": f"p{n}", "profile": "greedy", "off_template": [], "kind_hit": hit, "repeated_4gram_ratio": ratio}
                for n, hit in enumerate(hits)
            ]
            return {
                "task": "generate",
                "bundle": "m",
                "data_sha256": "d",
                "split": "test",
                "limit": None,
                "profiles": {"greedy": {}},
                "outputs": outputs,
            }

        result = compare_reports(report([True, True, True, None], 0.0), report([False, False, False, None], 0.2))
        self.assertEqual(result["kind_hit_by_prompt"]["keys"], 3)
        self.assertEqual(result["kind_hit_verdict"], "first higher")
        self.assertAlmostEqual(result["repeated_4gram_by_prompt"]["difference"], -0.2)
        self.assertEqual(result["repeated_4gram_verdict"], "first lower")
        self.assertEqual(result["verdict"], "no clear difference")
        old = report([False] * 4, 0.0)
        for row in old["outputs"]:
            del row["kind_hit"]
        self.assertNotIn("kind_hit_by_prompt", compare_reports(report([True] * 4, 0.0), old))

    def test_profile_groups_of_one_report(self):
        from evaluate.wiki_eval import compare_profiles

        flags = {"hot-s1": [1, 1, 0], "hot-s2": [1, 0, 0], "cold-s1": [0, 0, 0], "cold-s2": [0, 0, 0]}
        outputs = [
            {"id": f"p{n}", "profile": name, "off_template": ["species"] if flag else []}
            for name, values in flags.items()
            for n, flag in enumerate(values)
        ]
        report = {
            "task": "generate",
            "bundle": "m",
            "data_sha256": "d",
            "split": "dev",
            "limit": None,
            "profiles": {name: {} for name in flags},
            "outputs": outputs,
        }
        result = compare_profiles(report, ["hot-s1", "hot-s2"], ["cold-s1", "cold-s2"])
        self.assertAlmostEqual(result["off_template_by_prompt"]["difference"], 0.5)
        self.assertEqual(result["off_template_by_prompt"]["keys"], 3)
        self.assertAlmostEqual(result["off_template_rate_by_profile"]["hot-s1"], 2 / 3)
        for first, second in ((["hot-s1"], ["hot-s1"]), (["hot-s1"], ["warm"]), ([], ["cold-s1"])):
            with self.assertRaises(ValueError):
                compare_profiles(report, first, second)
        self.assertNotIn("kind_hit_by_prompt", result)

    def test_profile_groups_compare_kind_hits_repetition_and_junk(self):
        from evaluate.wiki_eval import compare_profiles

        # Prompt p2 has no kind; p0 and p1 hit their kind under "new" only.
        outputs = []
        for name, hits in (("new", [True, True, None]), ("old", [False, False, None])):
            for n, hit in enumerate(hits):
                outputs.append(
                    {
                        "id": f"p{n}",
                        "profile": name,
                        "off_template": [],
                        "kind_hit": hit,
                        "repeated_4gram_ratio": 0.1 * n,
                        "junk_symbols": int(name == "new" and n == 2),
                    }
                )
        report = {
            "task": "generate",
            "bundle": "m",
            "data_sha256": "d",
            "split": "test",
            "limit": None,
            "profiles": {"new": {}, "old": {}},
            "outputs": outputs,
        }
        result = compare_profiles(report, ["new"], ["old"])
        self.assertEqual(result["kind_hit_by_prompt"]["keys"], 2)
        self.assertEqual(result["kind_hit_by_prompt"]["difference"], 1.0)
        self.assertEqual(result["kind_hit_verdict"], "first higher")
        self.assertEqual(result["kind_hit_rate_by_profile"], {"new": 1.0, "old": 0.0})
        self.assertEqual(result["repeated_4gram_verdict"], "no clear difference")
        self.assertEqual(result["outputs_with_junk_symbols_by_profile"], {"new": 1, "old": 0})
        self.assertEqual(result["verdict"], "no clear difference")


if __name__ == "__main__":
    unittest.main()
