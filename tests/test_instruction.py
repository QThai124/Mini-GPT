import json
from pathlib import Path
import tempfile
import unittest

import torch

from data.instruction_dataset import InstructionDataset, encode_pair
from data.vi_tokenizer import load_text_tokenizer
from evaluate.instruction import lexical_scores
from train.common import file_hash, read_json


class InstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = read_json('outputs/v2-grouped/manifest.json')['tokenizer']
        cls.tokenizer = load_text_tokenizer(cls.spec['file'])
        cls.special = cls.spec['special_token_ids']

    def test_prompt_mask_first_answer_and_eos(self):
        prompt = 'Câu hỏi: Nước là gì?\nTrả lời:'
        response = ' Nước là một hợp chất.'
        item = encode_pair(self.tokenizer, prompt, response, 256, self.special)
        p = self.tokenizer.encode(prompt).ids
        a = self.tokenizer.encode(response).ids
        self.assertEqual(item['input_ids'].tolist(), [self.special['<bos>'], *p, *a])
        self.assertTrue((item['targets'][: len(p)] == -100).all())
        self.assertEqual(item['targets'][len(p) :].tolist(), [*a, self.special['<eos>']])
        self.assertEqual(self.tokenizer.decode(a), response)

    def test_no_silent_truncation_or_empty_answer(self):
        with self.assertRaisesRegex(ValueError, 'exceeds context'):
            encode_pair(self.tokenizer, 'Câu hỏi dài', ' Một câu trả lời dài.', 2, self.special)
        with self.assertRaises(ValueError):
            encode_pair(self.tokenizer, 'Hỏi', '', 256, self.special)

    def test_dataset_hash_counts_and_independent_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = {'prompt': 'Câu hỏi: Máy tính là gì?\nTrả lời:', 'response': ' Máy tính xử lý thông tin.'}
            source = folder / 'train.jsonl'
            source.write_text(json.dumps(row) + '\n', encoding='utf-8')
            pair = encode_pair(self.tokenizer, row['prompt'], row['response'], 256, self.special)
            spec = dict(self.spec)
            spec['file'] = str(Path(spec['file']).resolve())
            manifest = {
                'task': 'answer_only_instruction',
                'tokenizer': spec,
                'batch_contract': {'context_length': 256},
                'split': {
                    'files': {
                        'train': {
                            'file': str(source),
                            'sha256': file_hash(source),
                            'examples': 1,
                            'expected_targets_with_eos': int((pair['targets'] != -100).sum()),
                        }
                    }
                },
            }
            path = folder / 'manifest.json'
            path.write_text(json.dumps(manifest), encoding='utf-8')
            dataset = InstructionDataset('train', manifest_path=path)
            changed = dataset[0]
            changed['targets'].fill_(42)
            self.assertTrue(torch.equal(dataset[0]['targets'], pair['targets']))
            source.write_text('{}\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                InstructionDataset('train', manifest_path=path)

    def test_scores_do_not_reward_repeated_words(self):
        score = lexical_scores('nước nước nước nước', 'nước')
        self.assertAlmostEqual(score['token_f1'], 0.4)
        self.assertEqual(score['exact_match'], 0)
        self.assertEqual(lexical_scores('HÀ NỘI.', 'Hà Nội')['exact_match'], 1)


if __name__ == '__main__':
    unittest.main()
