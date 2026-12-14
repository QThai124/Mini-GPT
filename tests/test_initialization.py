import unittest
import torch
from models.gpt import GPTConfig, GPTLanguageModel
from train.initialization import initialize_gpt_normal


class InitializationTests(unittest.TestCase):
    def test_seeded_trainable_causal_model_with_independent_head(self):
        config = GPTConfig(vocab_size=40, context_length=12, n_layer=2, n_head=2, n_embd=16, dropout=0)

        def make():
            torch.manual_seed(19310)
            model = GPTLanguageModel(config)
            initialize_gpt_normal(model)
            return model

        a, b = make(), make()
        self.assertTrue(all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()))
        self.assertNotEqual(a.token_embedding.weight.data_ptr(), a.lm_head.weight.data_ptr())
        x = torch.tensor([[0, 5, 6, 7, 8, 9]])
        altered = x.clone()
        altered[0, 3:] = torch.tensor([11, 12, 13])
        torch.testing.assert_close(a(x)[:, :3], a(altered)[:, :3])
        before = a(x).detach().clone()
        optimizer = torch.optim.AdamW(a.parameters(), lr=0.001)
        loss = torch.nn.functional.cross_entropy(a(x).flatten(0, 1), torch.tensor([5, 6, 7, 8, 9, 1]))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, a(x)))
        b.load_state_dict(a.state_dict(), strict=True)
        torch.testing.assert_close(a(x), b(x), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
