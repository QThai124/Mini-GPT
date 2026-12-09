import unittest
from types import SimpleNamespace
import json
import tempfile
import hashlib
from pathlib import Path

import torch

from models.gpt import GPTConfig, GPTLanguageModel
from scripts.analysis.probe_continuation_tokens import probe_case, repeated_next_tokens, token_statistics, source_identity, run
from scripts.analysis.analyze_continuation_learning import sha256
from data.vi_tokenizer import train_tokenizer, encode_document
from train.checkpoint import save_checkpoint


class TokenProbeTests(unittest.TestCase):
    def test_legacy_wiki_identity_is_split_restricted(self):
        legacy = dict(id='42', url='https://vi.wikipedia.org/wiki/Test')
        self.assertEqual(source_identity(legacy, 'wiki_val'), ('wikimedia/wikipedia', 'wiki-42'))
        with self.assertRaises(ValueError):
            source_identity(legacy, 'train')
        with self.assertRaises(ValueError):
            source_identity(dict(id='42', url='https://example.com'), 'wiki_val')

    def test_rank_probabilities_and_ties(self):
        logits = torch.tensor([[0., 0., 0., 0.], [1., 4., 2., 3.]])
        result = token_statistics(logits, torch.tensor([2, 3]))
        self.assertEqual(result['rank'], [1, 2])
        self.assertAlmostEqual(result['target_probability'][0], .25)
        self.assertEqual(result['top1_correct'], [False, False])

    def test_repeated_next_token(self):
        self.assertEqual(repeated_next_tokens([4, 5, 6, 7, 4, 5, 6]), {7})
        self.assertEqual(repeated_next_tokens([4, 5]), set())

    def test_teacher_shift_against_independent_prefixes(self):
        torch.manual_seed(7)
        model = GPTLanguageModel(GPTConfig(vocab_size=16, context_length=16, n_layer=1,
                                         n_head=2, n_embd=8, dropout=.2))
        model.train()
        prefix, reference = [0, 5, 6], [7, 8, 9, 10]
        result = probe_case(model, prefix, reference)
        self.assertTrue(model.training)
        model.eval()
        for i, target in enumerate(reference):
            scores = model(torch.tensor([prefix+reference[:i]]))[0, -1]
            expected = -scores.log_softmax(-1)[target].item()
            self.assertAlmostEqual(result['teacher']['nll'][i], expected, places=5)
        self.assertLessEqual(len(result['generated_ids']), len(reference))

    def test_eos_stop_masks_reserved_tokens_and_restores_mode(self):
        class FixedModel(torch.nn.Module):
            config = SimpleNamespace(context_length=10)
            def forward(self, x):
                result = torch.zeros((*x.shape, 6), device=x.device)
                result[..., 0] = 100
                result[..., 2] = 90
                result[..., 1] = 80
                return result
        model = FixedModel()
        result = probe_case(model, [0, 3], [4, 5])
        self.assertEqual(result['stop'], 'eos')
        self.assertEqual(result['generated_ids'], [])
        self.assertEqual(len(result['rollout']), 1)
        self.assertTrue(model.training)

    def test_reject_cropped_or_control_reference(self):
        model = GPTLanguageModel(GPTConfig(vocab_size=8, context_length=3, n_layer=1, n_head=1, n_embd=4))
        for prefix, reference in [([0, 3, 4], [5, 6]), ([0, 3], [1])]:
            with self.assertRaises(ValueError):
                probe_case(model, prefix, reference)

    def test_saved_checkpoint_runner_and_hash_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            text = 'Một buổi sáng, em đi học cùng các bạn trong lớp.'
            tok = train_tokenizer([text] * 3)
            tok.save(str(root/'tokenizer.json'))
            specials = {'<bos>': 0, '<eos>': 1, '<pad>': 2}
            ids = encode_document(tok, text, specials)
            cfg = dict(model_type='gpt', vocab_size=tok.get_vocab_size(), context_length=16,
                       n_layer=1, n_head=1, n_embd=8, dropout=0.)
            model = GPTLanguageModel(GPTConfig(**{k:v for k,v in cfg.items() if k != 'model_type'}))
            save_checkpoint(root/'model.pt', dict(model_config=cfg, model=model.state_dict(),
                            provenance=dict(tokenizer_sha256=sha256(root/'tokenizer.json'))))
            case = dict(id='synthetic', group_id='g', source='VLUS06/VietOnlineNews', split='train',
                        text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                        prefix_ids=ids[:3], reference_ids=ids[3:5],
                        prefix_text=tok.decode(ids[1:3]), reference_text=tok.decode(ids[1:5]))
            design = dict(checkpoint_sha256=sha256(root/'model.pt'), tokenizer_file='tokenizer.json',
                          tokenizer_sha256=sha256(root/'tokenizer.json'), special_ids=specials, cases=[case])
            path = root/'cases.json'
            path.write_text(json.dumps(design), encoding='utf-8')
            result = run(root, path, root/'model.pt', root/'result', 'cpu')
            self.assertTrue((root/'result/results.json').exists())
            self.assertTrue(result['no_weight_updates'])
            self.assertEqual(result['aggregate']['train/VLUS06/VietOnlineNews']['targets'], 2)
            self.assertEqual(sha256(root/'model.pt'), design['checkpoint_sha256'])
            design['checkpoint_sha256'] = 'wrong'
            path.write_text(json.dumps(design), encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root, path, root/'model.pt', root/'blocked', 'cpu')
            self.assertFalse((root/'blocked').exists())


if __name__ == '__main__':
    unittest.main()
