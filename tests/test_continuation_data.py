import unittest
from unittest.mock import patch
import torch
from data.packed_continuation_dataset import PackedContinuationDataset


class ContinuationDataTests(unittest.TestCase):
    def test_packing_has_exact_shift_and_full_batch_budget(self):
        def initialize(obj, *args, **kwargs):
            obj._token_ids = torch.arange(19)
            obj.context_length = 4

        with patch('data.next_token_dataset.NextTokenDataset.__init__', initialize):
            data = PackedContinuationDataset(manifest_path='unused', full_batch_size=3)
        self.assertEqual(len(data), 3)
        self.assertEqual(data.target_count, 12)
        self.assertEqual(data.dropped_tail_targets, 6)
        self.assertTrue(torch.equal(torch.cat([data[i]['targets'] for i in range(3)]), torch.arange(1, 13)))
        for i in range(3):
            self.assertTrue(torch.equal(data[i]['input_ids'] + 1, data[i]['targets']))
        with self.assertRaises(ValueError):
            PackedContinuationDataset('val', manifest_path='unused')


if __name__ == '__main__':
    unittest.main()
