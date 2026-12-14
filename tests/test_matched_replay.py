import collections
import unittest
import torch
from data.matched_replay_dataset import MatchedReplayDataset


class FullBlocks:
    context_length = 4
    special_token_ids = {'<bos>': 0, '<eos>': 1, '<pad>': 2}
    ignore_index = -100
    vocab_size = 10000

    def __init__(self, count, offset=10):
        self.count = count
        self.offset = offset

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        tokens = torch.arange(5) + self.offset + index * 5
        return dict(input_ids=tokens[:-1], targets=tokens[1:])


class MatchedReplayTests(unittest.TestCase):
    def test_different_source_sizes_preserve_every_shuffled_replay_slot(self):
        replay = FullBlocks(100)
        control = MatchedReplayDataset(replay, FullBlocks(70, 1000), total_blocks=64, seed=113)
        added = MatchedReplayDataset(replay, FullBlocks(7, 2000), total_blocks=64, seed=113)
        order = torch.randperm(64, generator=torch.Generator().manual_seed(17)).tolist()
        counts = collections.Counter()
        for index in order:
            c, a = control.plan[index], added.plan[index]
            self.assertEqual(c[0], a[0])
            counts[c[0]] += len(added[index]['targets'])
            if c[0] == 'replay':
                self.assertEqual(c, a)
                for key in ['input_ids', 'targets']:
                    self.assertTrue(torch.equal(control[index][key], added[index][key]))
            else:
                self.assertFalse(torch.equal(control[index]['targets'], added[index]['targets']))
        self.assertEqual(counts, {'replay': 192, 'source': 64})
        self.assertEqual(control.replay_plan_sha256, added.replay_plan_sha256)
        self.assertEqual(control.target_count, added.target_count)
        # A source is not repeated until its full shuffled cycle is exhausted.
        indices = [j for kind, j in added.plan if kind == 'source']
        self.assertEqual(set(indices[:7]), set(range(7)))
        self.assertEqual(set(indices[7:14]), set(range(7)))

    def test_construction_is_rng_independent_and_restart_reproducible(self):
        a = MatchedReplayDataset(FullBlocks(20), FullBlocks(5, 1000), total_blocks=16, seed=71)
        torch.rand(200)
        b = MatchedReplayDataset(FullBlocks(20), FullBlocks(5, 1000), total_blocks=16, seed=71)
        self.assertEqual(a.plan, b.plan)
        self.assertEqual(a.plan_sha256, b.plan_sha256)
        c = MatchedReplayDataset(FullBlocks(20), FullBlocks(5, 1000), total_blocks=16, seed=72)
        self.assertNotEqual(a.plan, c.plan)

    def test_exposure_counts_match_consumed_targets_without_changing_plan(self):
        data = MatchedReplayDataset(FullBlocks(100), FullBlocks(7, 2000), total_blocks=64, seed=113)
        plan = data.plan
        fingerprint = data.plan_sha256
        rng = torch.get_rng_state().clone()
        report = data.exposure_summary()
        self.assertIs(data.plan, plan)
        self.assertEqual(data.plan_sha256, fingerprint)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        # Count the actual fixture targets; repeated presentations are not new data.
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(9))
        source_tokens = []
        for index in order.tolist():
            if data.plan[index][0] == 'source':
                source_tokens.extend(data[index]['targets'].tolist())
        r = report['source']
        self.assertEqual(r['planned_target_presentations'], len(source_tokens))
        self.assertEqual(r['distinct_target_positions'], len(set(source_tokens)))
        self.assertEqual((len(source_tokens), len(set(source_tokens))), (64, 28))
        self.assertEqual(r['block_visit_histogram'], {2: 5, 3: 2})
        self.assertEqual(r['unseen_blocks'], 0)
        self.assertEqual(r['pool_epoch_equivalents'], 16 / 7)
        self.assertEqual(report['replay']['block_visit_histogram'], {0: 52, 1: 48})
        self.assertEqual(sum(x['planned_target_presentations'] for x in report.values()), data.target_count)

    def test_exposure_does_not_materialize_or_claim_unique_content(self):
        class MetadataOnly(FullBlocks):
            def __getitem__(self, index):
                raise AssertionError('Planning must not load a pool')

        data = MatchedReplayDataset(MetadataOnly(100), MetadataOnly(100), total_blocks=16, seed=1)
        r = data.exposure_summary()['source']
        self.assertEqual(r['distinct_block_positions'], 4)
        self.assertEqual(r['unseen_blocks'], 96)
        self.assertEqual(r['min_presentations_per_pool_block'], 0)
        self.assertEqual(r['max_presentations_per_pool_block'], 1)

    def test_rejects_wrong_contract_and_masked_or_short_targets(self):
        for kwargs in [dict(total_blocks=15, seed=1), dict(total_blocks=True, seed=1), dict(total_blocks=16, seed=-1)]:
            with self.assertRaises(ValueError):
                MatchedReplayDataset(FullBlocks(20), FullBlocks(5), **kwargs)
        source = FullBlocks(5)
        source.context_length = 8
        with self.assertRaisesRegex(ValueError, 'context_length'):
            MatchedReplayDataset(FullBlocks(20), source, total_blocks=16, seed=1)

        class Masked(FullBlocks):
            def __getitem__(self, i):
                row = super().__getitem__(i)
                row['targets'][0] = -100
                return row

        data = MatchedReplayDataset(FullBlocks(20), Masked(5), total_blocks=16, seed=1)
        with self.assertRaisesRegex(ValueError, 'full target'):
            data[3]

        class Short(FullBlocks):
            def __getitem__(self, i):
                row = super().__getitem__(i)
                row['targets'] = row['targets'][:-1]
                return row

        data = MatchedReplayDataset(FullBlocks(20), Short(5), total_blocks=16, seed=1)
        with self.assertRaisesRegex(ValueError, 'full target'):
            data[3]


if __name__ == '__main__':
    unittest.main()
