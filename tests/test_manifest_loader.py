import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from data.vi_tokenizer import encode_document, load_text_tokenizer


class ManifestLoaderTests(unittest.TestCase):
    def test_legacy_default_and_custom_manifest_keep_separate_contracts(self):
        tokenizer_path = Path(__file__).resolve().parents[1] / "outputs/ngay-2/tokenizer-v1/tokenizer.json"
        tokenizer = load_text_tokenizer(tokenizer_path)
        ids = {name: tokenizer.token_to_id(name) for name in ("<bos>", "<eos>", "<pad>")}
        rows = [
            dict(id="one", text="Hôm nay trời đẹp, chúng tôi cùng đi học."),
            dict(id="two", text="Mẹ đang đọc sách trong thư viện."),
        ]
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        targets = sum(len(encode_document(tokenizer, row["text"], ids)) - 1 for row in rows)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train.jsonl").write_bytes(raw)
            manifest = dict(
                tokenizer=dict(
                    file=tokenizer_path.as_posix(),
                    sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                    vocab_size=8192,
                    special_token_ids=ids,
                ),
                split=dict(
                    files=dict(
                        train=dict(
                            file="train.jsonl",
                            sha256=hashlib.sha256(raw).hexdigest(),
                            articles=2,
                            expected_targets_with_eos=targets,
                        )
                    )
                ),
                batch_contract=dict(context_length=4, target_ignore_index=-100),
            )
            default = root / "outputs/ngay-2/manifest-v1.json"
            default.parent.mkdir(parents=True)
            default.write_text(json.dumps(manifest), encoding="utf-8")
            legacy = NextTokenDataset("train", root)
            self.assertEqual(legacy.context_length, 4)
            self.assertEqual(legacy.target_count, targets)
            manifest["batch_contract"]["context_length"] = 256
            (root / "custom.json").write_text(json.dumps(manifest), encoding="utf-8")
            custom = NextTokenDataset("train", root, manifest_path="custom.json")
            self.assertEqual(len(custom), 2)
            self.assertEqual(custom.target_count, legacy.target_count)
            batch = next(iter(build_dataloader(custom, 2, seed=42)))
            self.assertEqual(tuple(batch["input_ids"].shape), (2, 256))
            for inputs, labels in zip(batch["input_ids"], batch["targets"]):
                valid = int(labels.ne(-100).sum())
                self.assertTrue(torch.equal(inputs[1:valid], labels[: valid - 1]))
                self.assertTrue(inputs[valid:].eq(2).all())
                self.assertTrue(labels[valid:].eq(-100).all())
