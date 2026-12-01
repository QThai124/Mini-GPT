import unittest
import torch
from models.gpt import GPTConfig, GPTLanguageModel
from evaluate.context_contrast import PromptContrastModel, contrast_logits


class ContextContrastTests(unittest.TestCase):
    def model(self):
        torch.manual_seed(92)
        return GPTLanguageModel(GPTConfig(vocab_size=32,context_length=16,n_layer=2,n_head=2,n_embd=16,dropout=.1)).eval()

    def test_probability_ratio_and_invariances(self):
        p=torch.tensor([.55,.3,.15],dtype=torch.float64)
        q=torch.tensor([.8,.1,.1],dtype=torch.float64)
        expected=p**1.5/q**.5;expected/=expected.sum()
        actual=contrast_logits(p.log(),q.log(),.5).softmax(-1)
        self.assertTrue(torch.allclose(actual,expected,atol=1e-14))
        self.assertTrue(torch.allclose(actual,contrast_logits(p.log()+19,q.log()-33,.5).softmax(-1),atol=1e-14))
        self.assertTrue(torch.equal(contrast_logits(p.log(),q.log(),0),p.log()))

    def test_same_generated_history_no_state_change(self):
        m=self.model();before={k:v.clone() for k,v in m.state_dict().items()};seen=[]
        hook=m.register_forward_pre_hook(lambda module,args:seen.append(args[0].clone()))
        x=torch.tensor([[0,5,6,7,8,9]])
        with torch.inference_mode():
            wrapped=PromptContrastModel(m,[0,5,6],alpha=.5)
            output=wrapped(x)
        hook.remove()
        self.assertEqual([r.tolist() for r in seen],[[[0,5,6,7,8,9]],[[0,7,8,9]]])
        self.assertEqual(output.shape,(1,6,32))
        self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in before.items()))
        self.assertFalse(m.training)
        with self.assertRaisesRegex(ValueError,'changed or cropped'):wrapped(torch.tensor([[5,6,7]]))
        with self.assertRaisesRegex(ValueError,'inference-only'):wrapped.train()(x)

    def test_alpha_zero_rollout_exact(self):
        m=self.model();w=PromptContrastModel(m,[0,4,9],alpha=0)
        x=torch.tensor([[0,4,9]]);y=x.clone()
        with torch.inference_mode():
            for _ in range(8):
                a=m(x)[:,-1];b=w(y)[:,-1]
                self.assertTrue(torch.equal(a,b))
                x=torch.cat([x,a.argmax(-1,keepdim=True)],-1)
                y=torch.cat([y,b.argmax(-1,keepdim=True)],-1)
        self.assertTrue(torch.equal(x,y))
        for alpha in [-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):contrast_logits(torch.ones(3),torch.ones(3),alpha)


if __name__=='__main__':unittest.main()
