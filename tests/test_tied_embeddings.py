import io
import unittest
from dataclasses import replace
import torch
from models.gpt import GPTConfig, GPTLanguageModel
from train.initialization import initialize_gpt_normal


class TiedEmbeddingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config = GPTConfig(vocab_size=40, context_length=12, n_layer=2, n_head=2, n_embd=16, dropout=0)

    def test_sharing_removes_one_matrix_and_optimizer_duplicate(self):
        plain = GPTLanguageModel(self.config)
        tied = GPTLanguageModel(replace(self.config, tie_embeddings=True))
        self.assertIsNot(plain.token_embedding.weight, plain.lm_head.weight)
        self.assertIs(tied.token_embedding.weight, tied.lm_head.weight)
        self.assertEqual(
            sum(p.numel() for p in plain.parameters()) - sum(p.numel() for p in tied.parameters()), 40 * 16
        )
        optimizer = torch.optim.AdamW(tied.parameters())
        ids = [id(p) for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(ids), len(set(ids)))

    def test_gradient_equals_sum_of_input_and_output_paths(self):
        torch.manual_seed(19330)
        tied = GPTLanguageModel(replace(self.config, tie_embeddings=True))
        initialize_gpt_normal(tied)
        plain = GPTLanguageModel(self.config)
        plain.load_state_dict(tied.state_dict())
        x = torch.tensor([[0, 5, 6, 7, 8]])
        y = torch.tensor([5, 6, 7, 8, 1])
        for model in [plain, tied]:
            torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y).backward()
        torch.testing.assert_close(
            tied.token_embedding.weight.grad,
            plain.token_embedding.weight.grad + plain.lm_head.weight.grad,
            rtol=2e-6,
            atol=2e-7,
        )
        # The PAD row receives an output-class gradient even though it is
        # excluded from embedding lookups. It is not frozen after training.
        self.assertGreater(tied.token_embedding.weight.grad[2].abs().sum().item(), 0)

    def test_common_initial_weights_match_for_controlled_comparison(self):
        def create(tied):
            torch.manual_seed(19330)
            model = GPTLanguageModel(replace(self.config, tie_embeddings=tied))
            initialize_gpt_normal(model)
            return model

        plain, tied = create(False), create(True)
        for name, value in plain.state_dict().items():
            if name != 'lm_head.weight':
                self.assertTrue(torch.equal(value, tied.state_dict()[name]), name)

    def test_optimizer_update_and_weight_reload_keep_alias_and_predictions(self):
        config = replace(self.config, tie_embeddings=True)
        model = GPTLanguageModel(config)
        initialize_gpt_normal(model)
        x = torch.tensor([[0, 4, 5, 6]])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        torch.nn.functional.cross_entropy(model(x).flatten(0, 1), torch.tensor([4, 5, 6, 1])).backward()
        optimizer.step()
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = GPTLanguageModel(config)
        restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        self.assertIs(restored.token_embedding.weight, restored.lm_head.weight)
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)

    def test_configuration_rejects_truthy_non_boolean(self):
        with self.assertRaises(ValueError):
            replace(self.config, tie_embeddings='false')
