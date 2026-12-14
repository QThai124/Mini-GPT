"""Checksum-verified, local-only model inference."""

from pathlib import Path
import threading

import torch

from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, generate, generate_beam
from evaluate.next_token import next_token_distribution
from inference.prompt_check import judge, load_thresholds, prompt_nll
from train.common import create_model, file_hash, read_json, resolve_device


def original_manifest_sha256(edits, manifest):
    """Training-manifest hash of a bundle whose manifest copy has recorded value edits.

    A distributed bundle may replace absolute paths of the training machine in manifest.json.
    bundle.json then lists the new file hash and keeps the hash the weights were trained with.
    """
    if (
        not isinstance(edits, dict)
        or set(edits) != {"original_sha256", "changes"}
        or not isinstance(edits["original_sha256"], str)
        or not isinstance(edits["changes"], list)
        or not edits["changes"]
    ):
        raise ValueError("Invalid manifest edit record")
    for change in edits["changes"]:
        if not isinstance(change, dict) or not isinstance(change.get("pointer"), str) or "value" not in change:
            raise ValueError("Invalid manifest edit record")
        node = manifest
        try:
            for key in change["pointer"].split("/")[1:]:
                key = key.replace("~1", "/").replace("~0", "~")
                node = node[int(key)] if isinstance(node, list) else node[key]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ValueError("Manifest edit record does not match manifest.json") from None
        if node != change["value"]:
            raise ValueError("Manifest edit record does not match manifest.json")
    return edits["original_sha256"]


class InferenceEngine:
    def __init__(self, bundle, *, device="cpu", threads=2, use_kv_cache=None):
        self.root = Path(bundle).resolve()
        descriptor = read_json(self.root / "bundle.json")
        if descriptor.get("format") != "mini-gpt-inference-v1":
            raise ValueError("Unsupported inference bundle")
        required = {"model.pt", "tokenizer.json", "manifest.json"}
        if set(descriptor.get("files", {})) != required:
            raise ValueError("Inference bundle file list is incomplete or unexpected")
        for name, digest in descriptor["files"].items():
            path = (self.root / name).resolve()
            if not path.is_relative_to(self.root) or not path.is_file() or file_hash(path) != digest:
                raise ValueError(f"Bundle checksum mismatch: {name}")
        if type(threads) is not int or not 1 <= threads <= 32:
            raise ValueError("threads must be an integer from 1 to 32")
        torch.set_num_threads(threads)
        self.device = resolve_device(device)
        saved = torch.load(self.root / "model.pt", map_location="cpu", weights_only=True)
        if saved.get("format") != "mini-gpt-weights-v1":
            raise ValueError("Unsupported weights format")
        self.manifest = read_json(self.root / "manifest.json")
        if saved["provenance"]["tokenizer_sha256"] != descriptor["files"]["tokenizer.json"]:
            raise ValueError("Model and tokenizer do not match")
        manifest_sha256 = descriptor["files"]["manifest.json"]
        if "manifest_edits" in descriptor:
            manifest_sha256 = original_manifest_sha256(descriptor["manifest_edits"], self.manifest)
        if saved["provenance"]["manifest_sha256"] != manifest_sha256:
            raise ValueError("Model and dataset manifest do not match")
        config = saved["model_config"]
        if use_kv_cache is None:
            # Measured benefit on CPU; RTX 5090 FP32 runs showed no gain.
            use_kv_cache = self.device.type == 'cpu'
        elif type(use_kv_cache) is not bool:
            raise ValueError('use_kv_cache must be boolean or None for device default')
        self.use_kv_cache = use_kv_cache and config['model_type'] == 'gpt'
        if config["vocab_size"] != self.manifest["tokenizer"]["vocab_size"]:
            raise ValueError("Model and tokenizer vocabulary sizes differ")
        self.tokenizer = load_text_tokenizer(
            self.root / "tokenizer.json", expected_sha256=descriptor["files"]["tokenizer.json"]
        )
        self.model = create_model(config).to(self.device)
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.eval()
        self.info = descriptor
        self._lock = threading.Lock()
        self.prompt_thresholds = load_thresholds().get(descriptor["files"]["model.pt"])

    def default_settings(self):
        return GenerationConfig(
            temperature=0.8,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            valid_utf8=True,
            context_length=self.manifest['batch_contract']['context_length'],
            use_kv_cache=self.use_kv_cache,
            heal_trailing_space=True,
        )

    def next_token_distribution(self, prompt, config=None, *, top=10):
        """Top next tokens with raw (T=1) and processed probabilities and entropy."""
        if not isinstance(prompt, str) or len(prompt) > 8000:
            raise ValueError("Prompt must be text with at most 8000 characters")
        settings = config or self.default_settings()
        with self._lock:
            result = next_token_distribution(
                self.model,
                self.tokenizer,
                prompt,
                settings,
                special_ids=self.manifest["tokenizer"]["special_token_ids"],
                device=self.device,
                top=top,
            )
        result["bundle"] = self.info["name"]
        result['weights_sha256'] = self.info['files']['model.pt']
        result['tokenizer_sha256'] = self.info['files']['tokenizer.json']
        return result

    def check_prompt(self, prompt):
        """Out-of-domain check of a continuation prompt; None if this model has no calibrated thresholds."""
        if not isinstance(prompt, str) or len(prompt) > 8000:
            raise ValueError("Prompt must be text with at most 8000 characters")
        if self.prompt_thresholds is None:
            return None
        with self._lock:
            score = prompt_nll(
                self.model,
                self.tokenizer,
                prompt,
                special_ids=self.manifest["tokenizer"]["special_token_ids"],
                device=self.device,
                context_length=self.manifest["batch_contract"]["context_length"],
            )
        return judge(score, self.prompt_thresholds, prompt)

    def complete(self, prompt, config=None, *, cancel_event=None, context=None):
        """Continue ``prompt``; ``context`` is text read before it and left out of the result text."""
        if not isinstance(prompt, str) or len(prompt) > 8000:
            raise ValueError("Prompt must be text with at most 8000 characters")
        if context is not None and (not isinstance(context, str) or len(context) > 8000):
            raise ValueError("Context must be text with at most 8000 characters")
        settings = config or self.default_settings()
        if settings.max_new_tokens > 256:
            raise ValueError("Local demo allows at most 256 generated tokens per request")
        # Beam search only where it was measured: greedy decoding of a prompt alone, up to a sentence end.
        beam = settings.beam_width > 1 and context is None and settings.greedy and settings.stop_at_sentence_end
        with self._lock:
            if beam:
                result = generate_beam(
                    self.model,
                    self.tokenizer,
                    prompt,
                    settings,
                    special_ids=self.manifest["tokenizer"]["special_token_ids"],
                    device=self.device,
                    cancel_event=cancel_event,
                )
            else:
                result = generate(
                    self.model,
                    self.tokenizer,
                    prompt,
                    settings,
                    special_ids=self.manifest["tokenizer"]["special_token_ids"],
                    device=self.device,
                    cancel_event=cancel_event,
                    context=context,
                )
        result["bundle"] = self.info["name"]
        result['model_checkpoint_sha256'] = self.info['checkpoint_sha256']
        result['weights_sha256'] = self.info['files']['model.pt']
        result['tokenizer_sha256'] = self.info['files']['tokenizer.json']
        result['manifest_sha256'] = self.info['files']['manifest.json']
        read = len(self.tokenizer.encode(prompt, add_special_tokens=False).ids) + result.get("context_tokens", 0)
        result["context_truncated"] = 1 + read > settings.context_length
        return result
