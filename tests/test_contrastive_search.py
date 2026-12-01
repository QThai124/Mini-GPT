import unittest
import torch
from models.gpt import GPTConfig,GPTLanguageModel
from tests.test_prompt_boundary import fixture
from evaluate.generation import generate,GenerationConfig
from evaluate.contrastive_search import contrastive_scores,logits_and_hidden,contrastive_generate


class ContrastiveSearchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19382);torch.set_num_threads(1)
        self.tok=fixture();self.special={'<bos>':0,'<eos>':1,'<pad>':2}
        self.model=GPTLanguageModel(GPTConfig(vocab_size=self.tok.get_vocab_size(),context_length=32,
            n_layer=2,n_head=2,n_embd=16,dropout=.2)).eval()

    def test_formula_penalizes_reused_direction_not_probability_rank(self):
        p=torch.tensor([.55,.3,.1]);context=torch.tensor([[1.,0.,0.],[0.,1.,0.]])
        candidates=torch.tensor([[1.,0.,0.],[0.,0.,1.],[0.,1.,0.]])
        scores,sim=contrastive_scores(p,context,candidates,.6)
        self.assertTrue(torch.equal(sim,torch.tensor([1.,0.,1.])))
        self.assertTrue(torch.allclose(scores,torch.tensor([-.38,.12,-.56])))
        self.assertEqual(int(scores.argmax()),1)
        self.assertTrue(torch.equal(contrastive_scores(p,context,candidates,0)[0],p))
        for a in [-.1,1.1,float('nan')]:
            with self.assertRaises(ValueError):contrastive_scores(p,context,candidates,a)

    def test_hook_observes_actual_path_and_causal_context(self):
        x=torch.tensor([[0,4,5]])
        with torch.inference_mode():
            logits,h=logits_and_hidden(self.model,x)
            self.assertTrue(torch.equal(logits,self.model(x)))
            self.assertTrue(torch.equal(logits,self.model.lm_head(h)))
            y=torch.cat([x.expand(3,-1),torch.tensor([[6],[7],[8]])],dim=1)
            _,b=logits_and_hidden(self.model,y)
            self.assertTrue(torch.allclose(b[:,:-1],h.expand(3,-1,-1),atol=1e-6))
            for i in range(3):
                _,one=logits_and_hidden(self.model,y[i:i+1])
                self.assertTrue(torch.allclose(b[i],one[0],atol=1e-6))
        self.assertFalse(self.model.final_norm._forward_hooks)

    def test_alpha_zero_matches_greedy_and_preserves_state(self):
        self.model.train();before={k:v.clone() for k,v in self.model.state_dict().items()}
        rng=torch.get_rng_state().clone()
        for prompt in ['a','troi ','']:
            got=contrastive_generate(self.model,self.tok,prompt,alpha=0,max_new_tokens=8,special_ids=self.special)
            expected=generate(self.model,self.tok,prompt,GenerationConfig(max_new_tokens=8,greedy=True,
                context_length=32,valid_utf8=True),special_ids=self.special)
            for key in ['new_token_ids','text','stop']:self.assertEqual(got[key],expected[key])
        self.assertTrue(self.model.training)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(v,self.model.state_dict()[k]) for k,v in before.items()))
        self.assertFalse(self.model.final_norm._forward_hooks)

    def test_scores_recompute_and_limits_fail_closed(self):
        got=contrastive_generate(self.model,self.tok,'a',max_new_tokens=8,special_ids=self.special)
        for r in got['trace']:
            scores=.4*torch.tensor(r['probabilities'])-.6*torch.tensor(r['similarities'])
            self.assertTrue(torch.allclose(scores,torch.tensor(r['scores'])))
            self.assertEqual(r['chosen'],r['candidate_ids'][int(scores.argmax())])
            self.assertNotIn(r['chosen'],[0,2])
        got['text'].encode('utf8',errors='strict')
        for kwargs in [dict(candidates=0),dict(max_new_tokens=32),dict(alpha=float('inf'))]:
            with self.assertRaises(ValueError):contrastive_generate(self.model,self.tok,'a',special_ids=self.special,**kwargs)


if __name__=='__main__':unittest.main()
