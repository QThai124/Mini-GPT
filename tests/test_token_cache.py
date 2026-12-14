import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from data.next_token_dataset import NextTokenDataset
from data.packed_continuation_dataset import PackedContinuationDataset
from data.vi_tokenizer import train_tokenizer, load_text_tokenizer, encode_document, SPECIAL_TOKENS
from data.token_cache import file_sha, cache_identity, cache_path


class TokenCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cache = self.root / 'cache'
        texts = [
            'Tôi trồng một cây nhỏ. Mỗi sáng, tôi tưới nước cho cây.',
            'Dòng chữ <bos> và <eos> là văn bản, không phải mã điều khiển. 🙂',
            'Trời mưa.\r\nMẹ mang áo mưa cho con.',
        ] * 5
        tok = train_tokenizer(texts)
        tok.save(str(self.root / 'tokenizer.json'))
        tok = load_text_tokenizer(self.root / 'tokenizer.json')
        special = {t: tok.token_to_id(t) for t in SPECIAL_TOKENS}
        rows = [dict(id=str(i), text=t) for i, t in enumerate(texts)]
        (self.root / 'train.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8'
        )
        self.manifest = dict(
            tokenizer=dict(
                file='tokenizer.json',
                sha256=file_sha(self.root / 'tokenizer.json'),
                vocab_size=tok.get_vocab_size(),
                special_token_ids=special,
            ),
            batch_contract=dict(context_length=8, target_ignore_index=-100),
            split=dict(
                files=dict(
                    train=dict(
                        file='train.jsonl',
                        sha256=file_sha(self.root / 'train.jsonl'),
                        articles=len(rows),
                        expected_targets_with_eos=sum(len(encode_document(tok, t, special)) - 1 for t in texts),
                    )
                )
            ),
        )
        self.save_manifest()

    def save_manifest(self):
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest), encoding='utf-8')

    def dataset(self, cached=False, packed=False):
        cls = PackedContinuationDataset if packed else NextTokenDataset
        kw = dict(full_batch_size=4) if packed else {}
        return cls(
            'train',
            self.root,
            manifest_path='manifest.json',
            token_cache_directory=self.cache if cached else None,
            **kw,
        )

    def same(self, a, b):
        self.assertEqual(a._windows, b._windows)
        self.assertTrue(torch.equal(a._token_ids, b._token_ids))
        self.assertEqual(a.article_count, b.article_count)
        self.assertEqual(a.target_count, b.target_count)
        for i in range(len(a)):
            for key in ('input_ids', 'targets'):
                self.assertTrue(torch.equal(a[i][key], b[i][key]))

    def files(self):
        identity = cache_identity('train', self.manifest['split']['files']['train'], self.manifest['tokenizer'])
        p = cache_path(self.cache, identity)
        return p / 'tokens.pt', p / 'metadata.json'

    def test_cold_warm_and_packed_identical_without_reencoding(self):
        ordinary = self.dataset()
        cold = self.dataset(True)
        self.same(ordinary, cold)
        self.assertFalse(cold.token_cache_hit)
        with patch('data.next_token_dataset.encode_document', side_effect=AssertionError('Reencoded')):
            warm = self.dataset(True)
            self.assertTrue(warm.token_cache_hit)
            self.same(ordinary, warm)
        self.same(self.dataset(packed=True), self.dataset(True, True))
        before = warm._token_ids.clone()
        warm[0]['input_ids'].zero_()
        self.assertTrue(torch.equal(before, warm._token_ids))

    def test_context_reindexes_same_cache(self):
        self.dataset(True)
        self.manifest['batch_contract']['context_length'] = 19
        self.save_manifest()
        ordinary = self.dataset()
        with patch('data.next_token_dataset.encode_document', side_effect=AssertionError('Reencoded')):
            warm = self.dataset(True)
            self.assertTrue(warm.token_cache_hit)
            self.same(ordinary, warm)

    def test_changed_source_and_tokenizer_are_still_checked_on_hit(self):
        self.dataset(True)
        p = self.root / 'train.jsonl'
        original = p.read_bytes()
        p.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'Split file'):
            self.dataset(True)
        p.write_bytes(original)
        p = self.root / 'tokenizer.json'
        p.write_bytes(p.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'Tokenizer'):
            self.dataset(True)

    def test_corruption_incomplete_and_identity_fail_closed(self):
        self.dataset(True)
        tensor, meta = self.files()
        original = tensor.read_bytes()
        metadata = meta.read_bytes()
        tensor.write_bytes(original[:-3] + b'bad')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.dataset(True)
        tensor.write_bytes(original)
        m = json.loads(metadata)
        m['identity']['schema'] = 99
        meta.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.dataset(True)
        meta.unlink()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.dataset(True)

    def test_structural_corruption_detected_even_with_updated_digest(self):
        self.dataset(True)
        tensor, meta = self.files()
        payload = torch.load(tensor, weights_only=True)
        metadata = json.loads(meta.read_text())
        for kind in ('dtype', 'length', 'boundary', 'reserved', 'vocabulary'):
            with self.subTest(kind=kind):
                damaged = {k: v.clone() for k, v in payload.items()}
                if kind == 'dtype':
                    damaged['token_ids'] = damaged['token_ids'].float()
                elif kind == 'length':
                    damaged['lengths'][0] += 1
                elif kind == 'boundary':
                    damaged['token_ids'][0] = 10
                elif kind == 'reserved':
                    damaged['token_ids'][1] = self.manifest['tokenizer']['special_token_ids']['<pad>']
                else:
                    damaged['token_ids'][1] = self.manifest['tokenizer']['vocab_size']
                torch.save(damaged, tensor)
                metadata['tokens_sha256'] = file_sha(tensor)
                meta.write_text(json.dumps(metadata))
                with self.assertRaises(ValueError):
                    self.dataset(True)

    def test_encoder_version_changes_cache_identity(self):
        a = cache_identity('train', self.manifest['split']['files']['train'], self.manifest['tokenizer'])
        with patch('data.token_cache.tokenizers.__version__', 'different'):
            b = cache_identity('train', self.manifest['split']['files']['train'], self.manifest['tokenizer'])
        self.assertNotEqual(cache_path(self.cache, a), cache_path(self.cache, b))


if __name__ == '__main__':
    unittest.main()
