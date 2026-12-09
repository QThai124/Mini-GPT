import unittest
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from models.gpt import GPTConfig, GPTLanguageModel
from scripts.analysis.probe_context_relations import continuation_nll, score_pair, state_digest


class ContextRelationsTests(unittest.TestCase):
    def test_shift_and_no_state_change(self):
        torch.manual_seed(9)
        model = GPTLanguageModel(GPTConfig(vocab_size=17, context_length=12, n_layer=1, n_head=2, n_embd=8, dropout=.2))
        before = state_digest(model)
        got = continuation_nll(model,[0,3,4],[5,6,7])
        self.assertTrue(model.training)
        model.eval()
        with torch.inference_mode():
            logits = model(torch.tensor([[0,3,4,5,6]]))[0,2:]
            expected = F.cross_entropy(logits,torch.tensor([5,6,7]),reduction='sum').item()
        self.assertAlmostEqual(got['sum_nll'],expected,places=5)
        self.assertEqual(got['targets'],3)
        self.assertEqual(state_digest(model),before)

    def test_rejects_empty_and_cropping(self):
        model = GPTLanguageModel(GPTConfig(vocab_size=17, context_length=3, n_layer=1, n_head=1, n_embd=8))
        for p,c in [([],[3]),([0],[]),([0,3,4],[5,6])]:
            with self.assertRaises(ValueError): continuation_nll(model,p,c)

    def test_paired_direction_and_candidate_bias(self):
        class Cue(nn.Module):
            config = SimpleNamespace(context_length=12)
            def forward(self,x):
                logits = torch.zeros((*x.shape,7))
                logits[:,:,3] = 2  # Stable candidate preference does not imply context use.
                if self.use_context:
                    logits[:,:,4] += (x == 2).float()*5
                return logits
        model = Cue();model.use_context = False
        biased = score_pair(model,[[0,1],[0,2]],[[3],[4]])
        self.assertEqual(biased['correct'],[True,False])
        self.assertFalse(biased['both_correct'])
        self.assertEqual(biased['context_effect'],0)
        model.use_context = True
        sensitive = score_pair(model,[[0,1],[0,2]],[[3],[4]])
        self.assertTrue(sensitive['both_correct'])
        self.assertGreater(sensitive['context_effect'],0)


if __name__ == '__main__': unittest.main()
