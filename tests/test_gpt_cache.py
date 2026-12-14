"""Cached decoding must preserve causal positions, request isolation and outputs."""

from dataclasses import replace
import threading
import unittest

import torch

from evaluate.generation import GenerationConfig, generate
from evaluate.gpt_cache import GPTDecodeCache
from models.gpt import GPTConfig, GPTLanguageModel
from tests.test_training import FakeTokenizer


class GPTCacheTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(322)

    def model(self, backend='manual', context=16):
        return GPTLanguageModel(
            GPTConfig(
                vocab_size=8,
                context_length=context,
                n_layer=2,
                n_head=2,
                n_embd=16,
                dropout=0.3,
                attention_backend=backend,
            )
        ).eval()

    def test_chunk_and_single_token_logits_match_full_prefix(self):
        for backend in ('manual', 'sdpa'):
            model = self.model(backend).double()
            tokens = torch.tensor([[0, 3, 4, 5, 3, 6, 7, 5, 4]])
            cache = GPTDecodeCache(model, 16)
            before = torch.get_rng_state().clone()
            for start, end in ((0, 3), (3, 4), (4, 7), (7, 9)):
                actual = cache.forward(tokens[:, start:end])
                with torch.no_grad():
                    expected = model(tokens[:, :end])[:, -1]
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_reset_rebuilds_sliding_absolute_positions(self):
        for backend in ('manual', 'sdpa'):
            model = self.model(backend, context=4).double()
            cache = GPTDecodeCache(model, 4)
            tokens = torch.tensor([[0, 3, 4, 5, 6, 3, 7]])
            cache.forward(tokens[:, :4])
            with self.assertRaisesRegex(ValueError, 'reset'):
                cache.forward(tokens[:, 4:5])
            for end in (5, 6, 7):
                cache.reset()
                window = tokens[:, end - 4 : end]
                with torch.no_grad():
                    expected = model(window)[:, -1]
                torch.testing.assert_close(cache.forward(window), expected, atol=1e-10, rtol=1e-9)

    def test_request_caches_are_independent_and_do_not_change_weights(self):
        model = self.model()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        first, second = GPTDecodeCache(model, 16), GPTDecodeCache(model, 16)
        first.forward(torch.tensor([[0, 3, 4]]))
        second.forward(torch.tensor([[0, 6]]))
        actual = first.forward(torch.tensor([[7]]))
        with torch.no_grad():
            expected = model(torch.tensor([[0, 3, 4, 7]]))[:, -1]
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, state[key]))

    def test_generation_matches_with_filters_sampling_and_window_overflow(self):
        special = {'<bos>': 0, '<eos>': 1, '<pad>': 2}
        for backend in ('manual', 'sdpa'):
            model = GPTLanguageModel(
                GPTConfig(
                    vocab_size=6,
                    context_length=4,
                    n_layer=2,
                    n_head=2,
                    n_embd=16,
                    dropout=0.3,
                    attention_backend=backend,
                )
            ).eval()
            for prompt in ('a', 'abcabc'):
                for greedy in (True, False):
                    config = GenerationConfig(
                        max_new_tokens=12,
                        context_length=4,
                        seed=19,
                        greedy=greedy,
                        top_k=4,
                        repetition_penalty=1.1,
                        no_repeat_ngram_size=2,
                    )
                    a = generate(model, FakeTokenizer(), prompt, config, special_ids=special)
                    b = generate(
                        model, FakeTokenizer(), prompt, replace(config, use_kv_cache=True), special_ids=special
                    )
                    for key in ('new_token_ids', 'text', 'continuation', 'stop'):
                        self.assertEqual(a[key], b[key])

    def test_cancellation_and_training_mode_restoration(self):
        model = self.model().train()
        cancel = threading.Event()
        cancel.set()
        result = generate(
            model,
            FakeTokenizer(),
            'a',
            GenerationConfig(use_kv_cache=True, context_length=4),
            special_ids={'<bos>': 0, '<eos>': 1, '<pad>': 2},
            cancel_event=cancel,
        )
        self.assertEqual(result['stop'], 'cancelled')
        self.assertEqual(result['new_token_ids'], [])
        self.assertTrue(model.training)
        with self.assertRaisesRegex(ValueError, 'evaluation-only'):
            GPTDecodeCache(model, 4).forward(torch.tensor([[0, 3]]))

    def test_invalid_cache_settings_fail_explicitly(self):
        with self.assertRaises(ValueError):
            GenerationConfig(use_kv_cache=1)
        with self.assertRaises(ValueError):
            GPTDecodeCache(self.model(), 17)
        with self.assertRaises(ValueError):
            GPTDecodeCache(torch.nn.Linear(2, 2), 4)
        with self.assertRaises(ValueError):
            GPTDecodeCache(self.model(), 16).forward(torch.tensor([[0], [3]]))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA acceptance requires a GPU')
    def test_cuda_precisions_match_prefix_chunk_append_and_reset(self):
        for backend, dtype, tolerance in (
            ('manual', torch.float32, 2e-5),
            ('sdpa', torch.float32, 2e-5),
            ('sdpa', torch.float16, 0.003),
            ('sdpa', torch.bfloat16, 0.03),
        ):
            with self.subTest(backend=backend, dtype=dtype):
                model = self.model(backend).to(device='cuda', dtype=dtype)
                tokens = torch.tensor([[0, 3, 4, 5, 3, 6, 7, 5, 4]], device='cuda')
                cache = GPTDecodeCache(model, 16)
                for start, end in ((0, 3), (3, 4), (4, 7), (7, 9)):
                    actual = cache.forward(tokens[:, start:end])
                    with torch.no_grad():
                        expected = model(tokens[:, :end])[:, -1]
                    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                cache.reset()
                with torch.no_grad():
                    expected = model(tokens[:, 3:])[:, -1]
                torch.testing.assert_close(cache.forward(tokens[:, 3:]), expected, atol=tolerance, rtol=tolerance)


if __name__ == '__main__':
    unittest.main()
