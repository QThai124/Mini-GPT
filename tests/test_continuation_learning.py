import copy
import unittest

import torch

from scripts.analysis.analyze_continuation_learning import audit_curve, exposure_by_source, window_visits


class ExposureTests(unittest.TestCase):
    def test_matches_explicit_packed_target_stream_and_sampler(self):
        # BOS + content/EOS lengths; windows cross source boundaries and drop tail.
        records = [('a', 'g1', 3), ('b', 'g2', 5), ('a', 'g1', 2), ('c', 'g3', 4)]
        tokens = []
        for source, group, length in records:
            tokens.extend([(source, 'bos')] + [(source, 'document')] * length)
        context, batch, seed = 3, 2, 17
        windows = [tokens[i+1:i+context+1] for i in range(0, len(tokens)-context, context)]
        windows = windows[:len(windows)//batch*batch]
        state = dict(epoch=2, sample_offset=2, tokens_seen=(2*len(windows)+2)*context)
        expected = {s: dict(document=0, bos=0) for s in ('a', 'b', 'c')}
        for epoch in range(3):
            order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(seed+epoch)).tolist()
            if epoch == 2:
                order = order[:2]
            for i in order:
                for source, kind in windows[i]:
                    expected[source][kind] += 1
        actual = exposure_by_source(records, context, batch, state, seed)
        for source, counts in expected.items():
            self.assertEqual(actual['sources'][source]['trained_document_targets'], counts['document'])
            self.assertEqual(actual['sources'][source]['trained_bos_targets'], counts['bos'])
        self.assertEqual(actual['sources']['a']['groups'], 1)
        self.assertEqual(actual['sources']['c']['exposed_groups'], 0)

    def test_first_bos_excluded_and_no_global_rng_changes(self):
        torch.manual_seed(10)
        before = torch.get_rng_state().clone()
        result = exposure_by_source([('a', '1', 4), ('b', '2', 2)], 2, 1,
                                    dict(epoch=1, sample_offset=0, tokens_seen=6), 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(result['sources']['a']['trained_bos_targets'], 0)
        self.assertEqual(result['sources']['b']['trained_bos_targets'], 1)
        self.assertEqual(result['dropped_tail_targets'], 1)

    def test_invalid_state_and_budget_rejected(self):
        with self.assertRaises(ValueError):
            window_visits(3, dict(epoch=0, sample_offset=3), 42)
        with self.assertRaises(ValueError):
            exposure_by_source([('a', '1', 4)], 2, 1,
                               dict(epoch=1, sample_offset=0, tokens_seen=5), 42)


class CurveTests(unittest.TestCase):
    def fixture(self):
        import math
        rows = []
        total = 0
        for step, count, loss in [(1, 2, 2.), (2, 6, 4.)]:
            total += count
            m = dict(n_scored_tokens=count, sum_nll=count*loss, mean_nll=loss, perplexity=math.exp(loss))
            rows.append(dict(step=step, tokens_seen=total, train=m, learning_rate=.001))
        rows[-1]['validation'] = dict(n_scored_tokens=3, sum_nll=9., mean_nll=3., perplexity=math.exp(3))
        summary = dict(status='completed', state=dict(step=2, tokens_seen=8), last_validation=rows[-1]['validation'])
        return rows, summary, dict(total_steps=2)

    def test_token_weighting(self):
        result = audit_curve(*self.fixture())
        self.assertEqual(result['points'][0]['train_block_nll'], 3.5)
        self.assertFalse(result['train_validation_gap_interpretable'])

    def test_corrupt_history_rejected(self):
        for field, value in [('step', 5), ('tokens_seen', 1)]:
            rows, summary, config = copy.deepcopy(self.fixture())
            rows[0][field] = value
            with self.assertRaises(ValueError):
                audit_curve(rows, summary, config)
        rows, summary, config = self.fixture()
        rows[0]['train']['sum_nll'] = 0
        with self.assertRaises(ValueError):
            audit_curve(rows, summary, config)


if __name__ == '__main__':
    unittest.main()
