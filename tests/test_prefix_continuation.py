import unittest
import torch
from data.prefix_continuation_dataset import make_example


class PrefixContinuationTests(unittest.TestCase):
    def test_prefix_is_context_and_only_continuation_is_supervised(self):
        ids = list(range(10, 120))
        for prefix in [1, 3, 16, 32]:
            example = make_example(ids, prefix)
            self.assertEqual(example['input_ids'][0].item(), 0)
            self.assertEqual(len(example['input_ids']), prefix + 64)
            self.assertTrue(torch.equal(example['input_ids'][1:], torch.tensor(ids[:prefix+63])))
            self.assertTrue((example['targets'][:prefix] == -100).all())
            self.assertTrue(torch.equal(example['targets'][prefix:], torch.tensor(ids[prefix:prefix+64])))
            self.assertEqual(int((example['targets'] != -100).sum()), 64)
            self.assertEqual(example['input_ids'][prefix].item(), ids[prefix-1])

    def test_eos_can_be_final_target_without_splicing(self):
        body = list(range(10, 74)) + [1]
        example = make_example(body, 1)
        self.assertEqual(example['targets'][-1].item(), 1)
        with self.assertRaises(ValueError): make_example(body, 2)
        with self.assertRaises(ValueError): make_example(body, 0)


if __name__ == '__main__': unittest.main()
