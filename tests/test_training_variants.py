"""Numerical invariants for sequence-weighted loss, dynamic padding and batched decoding."""
import copy
from functools import partial
from pathlib import Path
import tempfile
import unittest
import torch

from data.next_token_loader import _collate_windows, build_dataloader
from data.vi_tokenizer import load_text_tokenizer
from evaluate.batch_generation import greedy_batch
from evaluate.generation import GenerationConfig, generate
from evaluate.metrics import token_loss
from models import GPTConfig, GPTLanguageModel
from tests.test_training import TinyDataset
from train.common import seed_everything
from train.trainer import TrainConfig, train_model
from evaluate.metrics import sequence_loss


class TrainingVariantsTests(unittest.TestCase):

    def test_short_and_long_answers_receive_equal_example_weight(self):
        logits = torch.tensor([[[2., 0.], [2., 0.]], [[0., 0.], [0., 0.]]])
        targets = torch.tensor([[0, -100], [0, 0]])
        nll, count, sequence_sum = sequence_loss(logits, targets)
        first = torch.nn.functional.cross_entropy(logits[0,:1], targets[0,:1])
        second = torch.nn.functional.cross_entropy(logits[1], targets[1])
        self.assertEqual(count, 3)
        torch.testing.assert_close(nll, first+2*second)
        torch.testing.assert_close(sequence_sum, first+second)
        with self.assertRaisesRegex(ValueError, 'Each sequence'):
            sequence_loss(logits, torch.full_like(targets, -100))

    def test_sequence_accumulation_handles_partial_batch(self):
        data = TinyDataset(count=5)
        original = torch.nn.Sequential(torch.nn.Embedding(8, 6), torch.nn.Linear(6, 8))
        candidates = [copy.deepcopy(original), copy.deepcopy(original)]
        val = build_dataloader(TinyDataset('val'), 3, dynamic_padding=True)
        with tempfile.TemporaryDirectory() as folder:
            for i, (batch, accumulation) in enumerate(((5,1),(2,3))):
                cfg = TrainConfig(epochs=1, batch_size=batch, grad_accumulation=accumulation, device='cpu',
                                  loss_reduction='sequence_mean', dynamic_padding=True, warmup_steps=0)
                train_model(candidates[i], data, val, cfg, Path(folder)/str(i), {}, {})
            for a,b in zip(candidates[0].parameters(), candidates[1].parameters()):
                torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-7)



    def setUp(self):
        torch.set_num_threads(2)
        seed_everything(123)

    def test_dynamic_padding_preserves_causal_loss_and_gradients(self):
        model = GPTLanguageModel(GPTConfig(vocab_size=8, context_length=8, n_layer=2, n_head=2, n_embd=16, dropout=0))
        samples = [TinyDataset()[1], TinyDataset()[2]]
        collate = partial(_collate_windows, context_length=8, pad_id=2, ignore_index=-100)
        fixed, dynamic = collate(samples), collate(samples, dynamic_padding=True)
        self.assertEqual(dynamic['input_ids'].shape, (2, 3))
        gradients = []
        for batch in (fixed, dynamic):
            model.zero_grad()
            nll, count = token_loss(model(batch['input_ids']), batch['targets'])
            (nll/count).backward()
            gradients.append([p.grad.clone() for p in model.parameters()])
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_dynamic_resume_matches_uninterrupted(self):
        cfg = TrainConfig(epochs=2, batch_size=2, grad_accumulation=2, device='cpu', dynamic_padding=True,
                          eval_every=2, checkpoint_every=2, seed=5, loss_reduction='sequence_mean')
        original = GPTLanguageModel(GPTConfig(vocab_size=8, context_length=4, n_layer=1, n_head=2, n_embd=8, dropout=.1))
        models = [copy.deepcopy(original), copy.deepcopy(original)]
        data = TinyDataset(); val = build_dataloader(TinyDataset('val'), 3, dynamic_padding=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            seed_everything(7)
            train_model(models[0], data, val, cfg, root/'full', {}, {})
            seed_everything(7)
            train_model(models[1], data, val, cfg, root/'part', {}, {}, stop_after_steps=2)
            seed_everything(888)
            train_model(models[1], data, val, cfg, root/'part', {}, {}, resume=root/'part/last.pt')
            for a, b in zip(models[0].parameters(), models[1].parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_batched_greedy_matches_single_and_keeps_prompt_positions(self):
        path = Path('outputs/v3-expanded/tokenizer/tokenizer.json')
        if not path.exists():
            self.skipTest('Project tokenizer not installed')
        tokenizer = load_text_tokenizer(path)
        model = GPTLanguageModel(GPTConfig(vocab_size=8192, context_length=64, n_layer=1, n_head=2, n_embd=16, dropout=0))
        ids = {'<bos>': 0, '<eos>': 1, '<pad>': 2}
        prompts = ['Xin chào', 'Câu hỏi: Thủ đô của Việt Nam là gì?\nTrả lời:']
        config = GenerationConfig(max_new_tokens=8, greedy=True, valid_utf8=True, context_length=64)
        single = [generate(model, tokenizer, p, config, special_ids=ids) for p in prompts]
        batched = greedy_batch(model, tokenizer, prompts, special_ids=ids, context_length=64, max_new_tokens=8)
        for a, b in zip(single, batched):
            self.assertEqual(a['new_token_ids'], b['new_token_ids'])
            self.assertEqual(a['continuation'], b['continuation'])
            self.assertEqual(a['stop'], b['stop'])
        self.assertTrue(model.training)


if __name__ == '__main__':
    unittest.main()
