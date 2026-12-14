import unittest
import torch
from train.common import create_model
from scripts.training.train_quality import initialize


class QualityInitializationTests(unittest.TestCase):
    def test_context_extension_preserves_original_positions_and_logits(self):
        config = {
            'model_type': 'gpt',
            'vocab_size': 32,
            'context_length': 8,
            'n_layer': 1,
            'n_head': 2,
            'n_embd': 16,
            'dropout': 0.0,
            'pad_token_id': 2,
        }
        torch.manual_seed(12)
        old = create_model(config).eval()
        saved = {'model_config': config, 'model': old.state_dict()}
        new = initialize(saved, {**config, 'context_length': 16}).eval()
        self.assertTrue(torch.equal(old.position_embedding.weight, new.position_embedding.weight[:8]))
        x = torch.tensor([[0, 3, 5, 7, 9, 6, 4, 1]])
        self.assertTrue(torch.equal(old(x), new(x)))
        self.assertFalse(torch.equal(new.position_embedding.weight[:8], new.position_embedding.weight[8:]))
        with self.assertRaisesRegex(ValueError, 'architecture'):
            initialize(saved, {**config, 'n_layer': 2})

    def test_dropout_may_change_without_changing_weights(self):
        config = {
            'model_type': 'gpt',
            'vocab_size': 32,
            'context_length': 8,
            'n_layer': 1,
            'n_head': 2,
            'n_embd': 16,
            'dropout': 0.1,
            'pad_token_id': 2,
        }
        torch.manual_seed(5)
        old = create_model(config).eval()
        new = initialize({'model_config': config, 'model': old.state_dict()}, {**config, 'dropout': 0.0})
        self.assertEqual(new.config.dropout, 0.0)
        x = torch.tensor([[0, 3, 5, 7]])
        self.assertTrue(torch.equal(old(x), new.eval()(x)))

    def test_lstm_warm_start_keeps_weights(self):
        config = {
            'model_type': 'lstm',
            'vocab_size': 32,
            'embedding_dim': 8,
            'hidden_size': 8,
            'num_layers': 1,
            'dropout': 0.1,
            'pad_token_id': 2,
        }
        torch.manual_seed(7)
        old = create_model(config).eval()
        new = initialize({'model_config': config, 'model': old.state_dict()}, {**config, 'dropout': 0.0}).eval()
        x = torch.tensor([[0, 3, 5, 7]])
        self.assertTrue(torch.equal(old(x), new(x)))
        with self.assertRaisesRegex(ValueError, 'architecture'):
            initialize({'model_config': config, 'model': old.state_dict()}, {**config, 'hidden_size': 16})

    def test_model_type_cannot_change(self):
        lstm = {
            'model_type': 'lstm',
            'vocab_size': 32,
            'embedding_dim': 8,
            'hidden_size': 8,
            'num_layers': 1,
            'dropout': 0.1,
            'pad_token_id': 2,
        }
        gpt = {
            'model_type': 'gpt',
            'vocab_size': 32,
            'context_length': 8,
            'n_layer': 1,
            'n_head': 2,
            'n_embd': 16,
            'dropout': 0.1,
            'pad_token_id': 2,
        }
        with self.assertRaisesRegex(ValueError, 'model type'):
            initialize({'model_config': lstm, 'model': create_model(lstm).state_dict()}, gpt)


if __name__ == '__main__':
    unittest.main()
