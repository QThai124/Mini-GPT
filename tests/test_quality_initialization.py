import unittest
import torch
from train.common import create_model
from scripts.training.train_quality import initialize


class QualityInitializationTests(unittest.TestCase):
    def test_context_extension_preserves_original_positions_and_logits(self):
        config={'model_type':'gpt','vocab_size':32,'context_length':8,'n_layer':1,'n_head':2,'n_embd':16,'dropout':0.,'pad_token_id':2}
        torch.manual_seed(12);old=create_model(config).eval()
        saved={'model_config':config,'model':old.state_dict()}
        new=initialize(saved,{**config,'context_length':16}).eval()
        self.assertTrue(torch.equal(old.position_embedding.weight,new.position_embedding.weight[:8]))
        x=torch.tensor([[0,3,5,7,9,6,4,1]])
        self.assertTrue(torch.equal(old(x),new(x)))
        self.assertFalse(torch.equal(new.position_embedding.weight[:8],new.position_embedding.weight[8:]))
        with self.assertRaisesRegex(ValueError,'architecture'):initialize(saved,{**config,'n_layer':2})

    def test_dropout_may_change_without_changing_weights(self):
        config={'model_type':'gpt','vocab_size':32,'context_length':8,'n_layer':1,'n_head':2,'n_embd':16,'dropout':0.1,'pad_token_id':2}
        torch.manual_seed(5);old=create_model(config).eval()
        new=initialize({'model_config':config,'model':old.state_dict()},{**config,'dropout':0.0})
        self.assertEqual(new.config.dropout,0.0)
        x=torch.tensor([[0,3,5,7]])
        self.assertTrue(torch.equal(old(x),new.eval()(x)))


if __name__=='__main__':unittest.main()
