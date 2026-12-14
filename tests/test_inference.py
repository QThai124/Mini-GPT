"""Portable bundles preserve weights, detect tampering and bound requests."""

from pathlib import Path
import tempfile
import threading
import unittest

import torch

from evaluate.generation import GenerationConfig
from inference.engine import InferenceEngine
from scripts.export_model import export_model
from train.checkpoint import load_checkpoint, save_checkpoint, verified_checkpoint
from train.common import create_model, data_provenance, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("outputs/v2-grouped/manifest.json")


class InferenceTests(unittest.TestCase):
    def test_verified_checkpoint_preserves_logits_and_rejects_mismatched_data(self):
        model, saved = verified_checkpoint(self.checkpoint, ROOT, MANIFEST, "cpu")
        model.eval()
        sample = torch.tensor([[0, 300, 400, 500]])
        with torch.no_grad():
            torch.testing.assert_close(self.original(sample), model(sample), rtol=0, atol=0)
        self.assertEqual(saved["state"]["step"], 123)
        changed = load_checkpoint(self.checkpoint)
        changed["provenance"]["tokenizer_sha256"] = "0" * 64
        path = self.root / "wrong-tokenizer.pt"
        save_checkpoint(path, changed)
        with self.assertRaisesRegex(ValueError, "Checkpoint/data mismatch: tokenizer_sha256"):
            verified_checkpoint(path, ROOT, MANIFEST, "cpu")

    def test_multitask_export_keeps_model_task_and_limits(self):
        manifest = read_json(ROOT / MANIFEST)
        manifest.update(
            task='answer_only_instruction',
            inference_task='multitask_instruction',
            design={'limitations': ['Fixture only']},
        )
        path = self.root / 'instruction-manifest.json'
        write_json(path, manifest)
        checkpoint = self.root / 'instruction.pt'
        save_checkpoint(
            checkpoint,
            {
                'model': self.original.state_dict(),
                'model_config': {
                    'model_type': 'gpt',
                    'vocab_size': 8192,
                    'context_length': 128,
                    'n_layer': 1,
                    'n_head': 2,
                    'n_embd': 8,
                    'dropout': 0.0,
                    'pad_token_id': 2,
                },
                'provenance': data_provenance(ROOT, path),
                'state': {'step': 1},
            },
        )
        result = export_model(checkpoint, path, self.root / 'instruction', root=ROOT)
        engine = InferenceEngine(self.root / 'instruction')
        self.assertEqual(engine.info['task'], 'multitask_instruction')
        self.assertIn('Fixture only', result['limitations'])
        self.assertNotIn(
            'Mechanically derived Wikipedia definition instructions, not general assistant training',
            result['limitations'],
        )

    def test_instruction_generation_never_evicts_supplied_evidence(self):
        from inference.instruction import answer_question

        # This instrumentation replaces the normal forward pass to force a
        # non-EOS output; cached GPT math is covered separately.
        engine = InferenceEngine(self.bundle, use_kv_cache=False)
        engine.info['task'] = 'multitask_instruction'
        prompt_prefixes = []
        token = engine.tokenizer.encode('a', add_special_tokens=False).ids[0]

        def recording_forward(inputs):
            prompt_prefixes.append(inputs[0].tolist())
            logits = torch.zeros(*inputs.shape, 8192)
            logits[..., token] = 10
            return logits

        engine.model.forward = recording_forward
        result = answer_question(engine, 'Ai có sách?', context='An có sách. Bình có bút.', max_new_tokens=256)
        expected = [0, *engine.tokenizer.encode(result['prompt'], add_special_tokens=False).ids]
        self.assertEqual(result['stop'], 'context_limit')
        self.assertTrue(result['prompt_preserved'])
        self.assertFalse(result['context_truncated'])
        self.assertFalse(result['retrieval_used'])
        for sequence in prompt_prefixes:
            self.assertEqual(sequence[: len(expected)], expected)
            self.assertLessEqual(len(sequence), 128)
        self.assertEqual(len(result['new_token_ids']), 128 - len(expected) + 1)

    def test_instruction_request_limit_cannot_be_bypassed_by_context_cap(self):
        from inference.instruction import answer_question

        engine = InferenceEngine(self.bundle)
        engine.info['task'] = 'multitask_instruction'
        for limit in (0, 257, True):
            with self.assertRaisesRegex(ValueError, '1 to 256'):
                answer_question(engine, 'Xin chào', max_new_tokens=limit)

    def setUp(self):
        torch.set_num_threads(2)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        config = {
            "model_type": "gpt",
            "vocab_size": 8192,
            "context_length": 128,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 8,
            "dropout": 0.0,
            "pad_token_id": 2,
        }
        self.original = create_model(config).eval()
        self.checkpoint = self.root / "original.pt"
        save_checkpoint(
            self.checkpoint,
            {
                "model": self.original.state_dict(),
                "model_config": config,
                "provenance": data_provenance(ROOT, MANIFEST),
                "state": {"step": 123},
            },
        )
        self.bundle = self.root / "bundle"
        export_model(self.checkpoint, MANIFEST, self.bundle, root=ROOT)

    def test_export_preserves_logits_without_training_corpus(self):
        engine = InferenceEngine(self.bundle)
        inputs = torch.tensor([[0, 300, 400, 500]])
        with torch.no_grad():
            torch.testing.assert_close(self.original(inputs), engine.model(inputs), rtol=0, atol=0)
        result = engine.complete("Hà Nội là", GenerationConfig(max_new_tokens=4, greedy=True, valid_utf8=True))
        self.assertTrue(result["text"].startswith("Hà Nội là"))
        self.assertNotIn("\ufffd", result["continuation"])
        self.assertEqual(result['model_checkpoint_sha256'], engine.info['checkpoint_sha256'])
        self.assertEqual(result['weights_sha256'], engine.info['files']['model.pt'])
        self.assertLessEqual(len(result["new_token_ids"]), 4)
        self.assertFalse((self.bundle / "splits").exists())

    def test_default_cache_is_explicit_and_can_be_disabled(self):
        from inference.instruction import answer_question

        engine = InferenceEngine(self.bundle)
        self.assertTrue(engine.use_kv_cache)
        result = engine.complete('Hà Nội là')
        self.assertTrue(result['config']['use_kv_cache'])
        engine.info['task'] = 'multitask_instruction'
        fast = answer_question(engine, 'Ai có sách?', context='An có sách.', max_new_tokens=8)
        engine.use_kv_cache = False
        original = answer_question(engine, 'Ai có sách?', context='An có sách.', max_new_tokens=8)
        self.assertFalse(original['config']['use_kv_cache'])
        self.assertEqual(fast['new_token_ids'], original['new_token_ids'])
        self.assertEqual(fast['stop'], original['stop'])
        self.assertFalse(InferenceEngine(self.bundle, use_kv_cache=False).use_kv_cache)
        self.assertTrue(InferenceEngine(self.bundle, use_kv_cache=True).use_kv_cache)
        with self.assertRaisesRegex(ValueError, 'use_kv_cache'):
            InferenceEngine(self.bundle, use_kv_cache=1)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device default requires a GPU')
    def test_cuda_default_and_explicit_cache_override_reach_instruction_generation(self):
        from inference.instruction import answer_question

        uncached = InferenceEngine(self.bundle, device='cuda')
        cached = InferenceEngine(self.bundle, device='cuda', use_kv_cache=True)
        self.assertFalse(uncached.use_kv_cache)
        self.assertTrue(cached.use_kv_cache)
        outputs = []
        for engine in (uncached, cached):
            engine.info['task'] = 'multitask_instruction'
            outputs.append(answer_question(engine, 'Ai có sách?', context='An có sách.', max_new_tokens=8))
        self.assertFalse(outputs[0]['config']['use_kv_cache'])
        self.assertTrue(outputs[1]['config']['use_kv_cache'])
        self.assertEqual(outputs[0]['new_token_ids'], outputs[1]['new_token_ids'])
        self.assertEqual(outputs[0]['stop'], outputs[1]['stop'])

    def test_tampered_tokenizer_is_rejected(self):
        path = self.bundle / "tokenizer.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "checksum mismatch: tokenizer"):
            InferenceEngine(self.bundle)

    def _bundle_with_absolute_manifest_path(self):
        """A bundle as exported on a training machine whose manifest names an absolute path."""
        import hashlib
        import json

        manifest_path, descriptor_path = self.bundle / "manifest.json", self.bundle / "bundle.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["selection"] = {"eval": "/home/user/work/run/src/configs/wiki-eval-v1", "files": {"a/b.jsonl": "x"}}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        saved = torch.load(self.bundle / "model.pt", map_location="cpu", weights_only=True)
        saved["provenance"]["manifest_sha256"] = digest
        torch.save(saved, self.bundle / "model.pt")
        descriptor = read_json(descriptor_path)
        descriptor["files"]["manifest.json"] = digest
        descriptor["files"]["model.pt"] = hashlib.sha256((self.bundle / "model.pt").read_bytes()).hexdigest()
        write_json(descriptor_path, descriptor)
        InferenceEngine(self.bundle)
        return digest

    def test_distributed_manifest_replaces_absolute_paths_and_keeps_training_hash(self):
        from scripts.packaging.build_course_package import relative_bundle_manifest

        self.assertIsNone(relative_bundle_manifest(self.bundle, ROOT))
        original = self._bundle_with_absolute_manifest_path()
        record = relative_bundle_manifest(self.bundle, ROOT)
        self.assertEqual(record["original_sha256"], original)
        self.assertEqual(
            [(c["pointer"], c["value"]) for c in record["changes"]], [("/selection/eval", "configs/wiki-eval-v1")]
        )
        self.assertNotIn("/home/", (self.bundle / "manifest.json").read_text(encoding="utf-8"))
        engine = InferenceEngine(self.bundle)
        self.assertEqual(engine.manifest["selection"]["eval"], "configs/wiki-eval-v1")
        self.assertNotEqual(engine.info["files"]["manifest.json"], original)
        before = (self.bundle / "bundle.json").read_bytes()
        self.assertIsNone(relative_bundle_manifest(self.bundle, ROOT))
        self.assertEqual(before, (self.bundle / "bundle.json").read_bytes())

    def test_distributed_bundle_name(self):
        from scripts.packaging.build_course_package import named_bundle

        current = read_json(self.bundle / "bundle.json")["name"]
        self.assertIsNone(named_bundle(self.bundle, current))
        record = named_bundle(self.bundle, "gpt-demo")
        self.assertEqual((record["original"], record["value"]), (current, "gpt-demo"))
        self.assertEqual(InferenceEngine(self.bundle).info["name"], "gpt-demo")

    def test_manifest_edit_record_must_match_manifest_and_weights(self):
        import hashlib
        from scripts.packaging.build_course_package import relative_bundle_manifest

        self._bundle_with_absolute_manifest_path()
        relative_bundle_manifest(self.bundle, ROOT)
        descriptor_path, manifest_path = self.bundle / "bundle.json", self.bundle / "manifest.json"
        edited = read_json(descriptor_path)
        wrong = dict(edited, manifest_edits=dict(edited["manifest_edits"], original_sha256="0" * 64))
        write_json(descriptor_path, wrong)
        with self.assertRaisesRegex(ValueError, "dataset manifest do not match"):
            InferenceEngine(self.bundle)
        write_json(descriptor_path, dict(edited, manifest_edits={"original_sha256": "0" * 64}))
        with self.assertRaisesRegex(ValueError, "Invalid manifest edit record"):
            InferenceEngine(self.bundle)
        manifest_path.write_text(
            manifest_path.read_text(encoding="utf-8").replace('"configs/wiki-eval-v1"', '"configs/other"'),
            encoding="utf-8",
        )
        edited["files"]["manifest.json"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        write_json(descriptor_path, edited)
        with self.assertRaisesRegex(ValueError, "does not match manifest.json"):
            InferenceEngine(self.bundle)

    def test_absolute_path_without_repository_match_is_refused(self):
        import hashlib
        import json
        from scripts.packaging.build_course_package import relative_bundle_manifest

        manifest_path, descriptor_path = self.bundle / "manifest.json", self.bundle / "bundle.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["eval"] = "/home/user/private/notes"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        descriptor = read_json(descriptor_path)
        descriptor["files"]["manifest.json"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        write_json(descriptor_path, descriptor)
        before = manifest_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "no unique repository path"):
            relative_bundle_manifest(self.bundle, ROOT)
        self.assertEqual(before, manifest_path.read_bytes())

    def test_export_never_overwrites_bundle(self):
        original = (self.bundle / "model.pt").read_bytes()
        with self.assertRaises(FileExistsError):
            export_model(self.checkpoint, MANIFEST, self.bundle, root=ROOT)
        self.assertEqual(original, (self.bundle / "model.pt").read_bytes())

    def test_request_limits_and_cancellation(self):
        engine = InferenceEngine(self.bundle)
        with self.assertRaisesRegex(ValueError, "8000"):
            engine.complete("x" * 8001)
        with self.assertRaisesRegex(ValueError, "256"):
            engine.complete("a", GenerationConfig(max_new_tokens=257))
        cancel = threading.Event()
        cancel.set()
        result = engine.complete("Tiếng Việt", cancel_event=cancel)
        self.assertEqual(result["stop"], "cancelled")
        self.assertEqual(result["new_token_ids"], [])
        self.assertEqual(result["text"], "Tiếng Việt")

    def test_default_continuation_heals_trailing_space(self):
        from evaluate.utf8 import byte_level_tokens

        engine = InferenceEngine(self.bundle, use_kv_cache=False)
        raw = byte_level_tokens(engine.tokenizer)
        glued = engine.tokenizer.encode('a', add_special_tokens=False).ids[0]

        def prefers_glued(inputs):
            logits = torch.zeros(*inputs.shape, 8192)
            logits[..., glued] = 10
            return logits

        engine.model.forward = prefers_glued
        plain = engine.complete('Hà Nội là ', GenerationConfig(max_new_tokens=2, greedy=True))
        self.assertEqual(plain['new_token_ids'][0], glued)
        result = engine.complete('Hà Nội là ')
        self.assertEqual(result['prompt_boundary']['healed_ascii_spaces'], 1)
        first = result['new_token_ids'][0]
        self.assertTrue(
            raw[first].startswith(b' ') or first == engine.manifest['tokenizer']['special_token_ids']['<eos>']
        )
        self.assertTrue(result['text'].startswith('Hà Nội là '))
        self.assertFalse(result['text'].startswith('Hà Nội là  '))

    def scripted(self, prompt, text, **settings):
        """Generate greedily while the model is forced to spell ``text``."""
        engine = InferenceEngine(self.bundle, use_kv_cache=False)
        script = engine.tokenizer.encode(text, add_special_tokens=False).ids
        start = 1 + len(engine.tokenizer.encode(prompt, add_special_tokens=False).ids)

        def forward(inputs):
            logits = torch.zeros(*inputs.shape, 8192)
            logits[..., script[min(inputs.shape[1] - start, len(script) - 1)]] = 10
            return logits

        engine.model.forward = forward
        return engine.complete(
            prompt, GenerationConfig(max_new_tokens=len(script), greedy=True, context_length=128, **settings)
        )

    def test_stop_at_sentence_end(self):
        result = self.scripted('Hà Nội', ' có giá 3.5 triệu. Sau đó', stop_at_sentence_end=True)
        self.assertEqual(result['stop'], 'sentence_end')
        self.assertEqual(result['continuation'], ' có giá 3.5 triệu.')
        quoted = self.scripted('Hà Nội', ' nói "đúng vậy!" rồi đi', stop_at_sentence_end=True, valid_utf8=True)
        self.assertEqual(quoted['continuation'], ' nói "đúng vậy!"')
        line = self.scripted('Hà Nội', ' là thủ đô\nViệt Nam', stop_at_sentence_end=True)
        self.assertEqual((line['continuation'], line['stop']), (' là thủ đô', 'sentence_end'))
        plain = self.scripted('Hà Nội', ' có giá 3.5 triệu. Sau đó')
        self.assertEqual(plain['stop'], 'max_new_tokens')
        self.assertEqual(plain['continuation'], ' có giá 3.5 triệu. Sau đó')
        with self.assertRaises(ValueError):
            GenerationConfig(stop_at_sentence_end=1)


if __name__ == "__main__":
    unittest.main()
