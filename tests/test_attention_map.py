"""Attention maps reproduce the model's own attention and region shares add up."""

import unittest

import torch

from models.gpt import GPTConfig, GPTLanguageModel
from scripts.attention_map import capture_attention, pick_cases, region_shares, review_labels, spearman


class AttentionMapTests(unittest.TestCase):
    def model(self, backend):
        torch.manual_seed(0)
        config = GPTConfig(vocab_size=64, context_length=16, n_layer=2, n_head=2, n_embd=8,
                           dropout=0.1, pad_token_id=2, attention_backend=backend)
        return GPTLanguageModel(config).eval()

    def test_recomputed_weights_match_both_backends(self):
        inputs = torch.tensor([[0, 5, 9, 11, 30, 7, 4]])
        for backend in ('manual', 'sdpa'):
            weights, difference = capture_attention(self.model(backend), inputs)
            self.assertEqual(len(weights), 2)
            self.assertLess(difference, 1e-5)
            for layer in weights:
                self.assertEqual(tuple(layer.shape), (2, 7, 7))
                torch.testing.assert_close(layer.sum(-1), torch.ones(2, 7))
                self.assertTrue(torch.all(layer.triu(1) == 0))

    def test_hooks_are_removed_and_training_mode_rejected(self):
        model = self.model('manual')
        capture_attention(model, torch.tensor([[0, 1, 3]]))
        self.assertFalse(any(block.attn._forward_hooks for block in model.blocks))
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            capture_attention(model.train(), torch.tensor([[0, 1, 3]]))
        self.assertFalse(any(block.attn._forward_hooks for block in model.blocks))

    def test_mismatch_is_reported(self):
        model = self.model('manual')
        original = model.blocks[0].attn.forward
        model.blocks[0].attn.forward = lambda x: original(x) + 1
        with self.assertRaisesRegex(RuntimeError, 'differs'):
            capture_attention(model, torch.tensor([[0, 1, 3]]))

    def test_region_shares_use_continuation_queries_only(self):
        # <bos>, two prompt tokens, two continuation tokens. Queries 2 and 3
        # predict the continuation; query 4 has nothing left to predict.
        weights = torch.zeros(1, 5, 5)
        weights[0, 0, 0] = 1
        weights[0, 1, :2] = torch.tensor([.5, .5])
        weights[0, 2, :3] = torch.tensor([.5, .25, .25])
        weights[0, 3, :4] = torch.tensor([0., .5, 0., .5])
        weights[0, 4, :5] = 1 / 5  # ignored
        shares = region_shares(weights, 2)
        self.assertAlmostEqual(shares['bos'], .25)
        self.assertAlmostEqual(shares['prompt'], .5)
        self.assertAlmostEqual(shares['continuation'], .25)
        self.assertAlmostEqual(shares['prompt_excluding_bos'], (1 + .5) / 2)
        # Query 2 sees two non-<bos> keys, both prompt: uniform share 1, lift 1.
        # Query 3 sees three, two prompt: uniform 2/3, actual 1/2, lift 0.75.
        self.assertAlmostEqual(shares['prompt_lift'], (1 + .75) / 2)
        with self.assertRaises(ValueError):
            region_shares(weights, 4)

    def test_labels_cases_and_rank_correlation(self):
        mapping = [{'sample_id': 'P1-X', 'original_id': 'd02', 'arm': 'control'},
                   {'sample_id': 'P1-Y', 'original_id': 'd02', 'arm': 'candidate'},
                   {'sample_id': 'P2-X', 'original_id': 'd01', 'arm': 'control'}]
        full = lambda r, c, e: {'relevance': r, 'entities': c, 'coherence': e}
        reviews = [{'packet_sha256': 'h', 'reviewer_slot': 'A', 'rows': [
                        {'sample_id': 'P1-X', 'scores': full(2, 2, 1)},
                        {'sample_id': 'P1-Y', 'scores': full(0, 0, 0)},
                        {'sample_id': 'P2-X', 'scores': full(1, 1, 0)}]},
                   {'packet_sha256': 'h', 'reviewer_slot': 'B', 'rows': [
                        {'sample_id': 'P1-X', 'scores': full(1, 1, 1)},
                        {'sample_id': 'P2-X', 'scores': full(1, None, 0)}]}]
        labels = review_labels('h', mapping, reviews, 'control')
        self.assertEqual(labels, {'d02': {'score': 8, 'passed': True, 'by_reviewer': {'A': 5, 'B': 3}}})
        with self.assertRaisesRegex(ValueError, 'packet'):
            review_labels('other', mapping, reviews, 'control')
        rows = [{'id': 'd03', 'score': 2}, {'id': 'd01', 'score': 2}, {'id': 'd02', 'score': 9},
                {'id': 'd04', 'score': 9}, {'id': 'x'}]
        self.assertEqual(pick_cases(rows), ('d02', 'd01'))
        self.assertAlmostEqual(spearman([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))


if __name__ == '__main__':
    unittest.main()
