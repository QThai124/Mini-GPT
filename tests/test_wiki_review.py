"""Blind grading packets keep model identities out and refuse incomplete or mismatched labels."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from evaluate.wiki_review import CRITERIA, cohen_kappa, compare_labels, export_packet

PROFILES = {"greedy": {"greedy": True}, "seed42": {"seed": 42}}


def report(bundle, weights, prompts_sha, texts):
    outputs = [
        {
            "id": pid,
            "group": "person",
            "profile": profile,
            "prompt": f"{pid} là",
            "continuation": texts.format(pid=pid, profile=profile),
        }
        for pid in ("p1", "p2", "p3")
        for profile in PROFILES
    ]
    return {
        "task": "generate",
        "limit": None,
        "bundle": bundle,
        "weights_sha256": weights,
        "data_sha256": prompts_sha,
        "split": "dev",
        "profiles": PROFILES,
        "outputs": outputs,
    }


class WikiReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prompts = self.root / "prompts.jsonl"
        rows = [
            {"id": pid, "prompt": f"{pid} là", "source": {"sentence": f"{pid} là một người.", "url": "u"}}
            for pid in ("p1", "p2", "p3")
        ]
        self.prompts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        sha = hashlib.sha256(self.prompts.read_bytes()).hexdigest()
        self.control = report("model-old", "a" * 64, sha, " văn bản cũ {pid} {profile}")
        self.candidate = report("model-new", "b" * 64, sha, " văn bản mới {pid} {profile}")

    def export(self):
        out = self.root / "packet"
        export_packet(self.control, self.candidate, self.prompts, out)
        return out

    def test_packet_hides_models_and_pairs_same_prompt(self):
        out = self.export()
        packet_text = (out / "packet.json").read_text(encoding="utf-8")
        for secret in ("model-old", "model-new", "a" * 64, "control", "candidate"):
            self.assertNotIn(secret, packet_text)
        packet = json.loads(packet_text)
        self.assertEqual(len(packet["pairs"]), 6)
        mapping = json.loads((out / "mapping-private.json").read_text(encoding="utf-8"))
        self.assertEqual({s["arm"] for s in mapping["samples"]}, {"control", "candidate"})
        for pair in packet["pairs"]:
            ids = {s["prompt_id"] for s in mapping["samples"] if s["sample_id"].startswith(pair["pair_id"])}
            self.assertEqual(len(ids), 1)
        self.assertIn("Câu nguồn Wikipedia", (out / "form-A.html").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            export_packet(self.control, self.candidate, self.prompts, out)

    def test_mismatched_reports_are_refused(self):
        other = copy.deepcopy(self.candidate)
        other["profiles"] = {"greedy": {"greedy": True}}
        with self.assertRaises(ValueError):
            export_packet(self.control, other, self.prompts, self.root / "x")
        with self.assertRaises(ValueError):
            export_packet(self.control, self.control, self.prompts, self.root / "y")
        # A model's own context length is not a decoding difference.
        longer = copy.deepcopy(self.candidate)
        longer["profiles"] = {name: {**fields, "context_length": 256} for name, fields in PROFILES.items()}
        export_packet(self.control, longer, self.prompts, self.root / "z")

    def labels(self, out, slot, grader, fail_candidates):
        blank = json.loads((out / f"labels-{slot}-blank.json").read_text(encoding="utf-8"))
        mapping = json.loads((out / "mapping-private.json").read_text(encoding="utf-8"))
        arm = {s["sample_id"]: s["arm"] for s in mapping["samples"]}
        for row in blank["rows"]:
            fail = arm[row["sample_id"]] == ("candidate" if fail_candidates else "control")
            row["marks"] = {key: int(not (fail and key == "subject")) for key in CRITERIA}
            row["note"] = "sai chủ thể" if fail else ""
        return {**blank, "grader": grader}, mapping

    def test_compare_reports_rates_kappa_and_difference(self):
        out = self.export()
        a, mapping = self.labels(out, "A", "Người 1", fail_candidates=False)
        b, _ = self.labels(out, "B", "Người 2", fail_candidates=False)
        result = compare_labels(out / "packet.json", mapping, [a, b])
        first = result["graders"]["Người 1"]
        self.assertEqual((first["rates"]["control"]["pass"], first["rates"]["candidate"]["pass"]), (0.0, 1.0))
        self.assertEqual(first["candidate_minus_control"]["difference"], 1.0)
        self.assertEqual(result["kappa"]["pass"], 1.0)
        self.assertEqual(result["disagreements"], [])

    def test_mean_over_graders_is_resampled_by_prompt(self):
        out = self.export()
        a, mapping = self.labels(out, "A", "Người 1", fail_candidates=False)
        b, _ = self.labels(out, "B", "Người 2", fail_candidates=True)
        result = compare_labels(out / "packet.json", mapping, [a, b])
        self.assertEqual(result["graders"]["Người 1"]["candidate_minus_control"]["difference"], 1.0)
        self.assertEqual(result["graders"]["Người 2"]["candidate_minus_control"]["difference"], -1.0)
        pooled = result["candidate_minus_control_mean_over_graders"]
        self.assertEqual((pooled["difference"], pooled["low"], pooled["high"], pooled["keys"]), (0.0, 0.0, 0.0, 3))
        single = compare_labels(out / "packet.json", mapping, [a])
        self.assertEqual(
            single["candidate_minus_control_mean_over_graders"], single["graders"]["Người 1"]["candidate_minus_control"]
        )

    def test_form_keeps_progress_and_warns_before_saving_without_reasons(self):
        page = (self.export() / "form-A.html").read_text(encoding="utf-8")
        for part in ('id="load"', "localStorage", "chưa ghi lý do", "Trang tự giữ phần đã chấm"):
            self.assertIn(part, page)
        self.assertNotIn("Trang không tự lưu", page)
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed; script syntax not checked")
        script = self.root / "form.js"
        script.write_text(page.split("<script>", 1)[1].rsplit("</script>", 1)[0], encoding="utf-8")
        checked = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_incomplete_or_same_grader_labels_are_refused(self):
        out = self.export()
        a, mapping = self.labels(out, "A", "Người 1", fail_candidates=True)
        b, _ = self.labels(out, "B", "người 1", fail_candidates=True)
        with self.assertRaises(ValueError):
            compare_labels(out / "packet.json", mapping, [a, b])
        a["rows"][0]["marks"]["fluent"] = None
        with self.assertRaises(ValueError):
            compare_labels(out / "packet.json", mapping, [a])
        a["rows"][0]["marks"]["fluent"] = 0
        a["rows"][0]["note"] = ""
        with self.assertRaises(ValueError):
            compare_labels(out / "packet.json", mapping, [a])

    def test_kappa(self):
        self.assertEqual(cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
        self.assertAlmostEqual(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)
        self.assertIsNone(cohen_kappa([1, 1], [1, 1]))


if __name__ == "__main__":
    unittest.main()
