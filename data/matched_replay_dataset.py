"""A fixed token budget with identical replay slots across paired data arms."""

import hashlib
import json
import random
from collections import Counter
from torch.utils.data import Dataset


def _draw_blocks(size, count, seed):
    rng = random.Random(seed)
    indices = []
    while len(indices) < count:
        cycle = list(range(size))
        rng.shuffle(cycle)
        indices.extend(cycle[: count - len(indices)])
    return indices


class MatchedReplayDataset(Dataset):
    """One source slot per ``source_every`` slots; all other slots are replay.

    The trainer may shuffle the fixed slots. Equal dataset lengths and training
    seeds then give equal replay at the same updates, even when the two source
    pools differ in length. Complete one epoch to spend the exact source dose.
    Source pools must contain full, unpadded next-token blocks.
    """

    def __init__(self, replay, source, *, total_blocks, seed, source_every=4):
        if (
            type(total_blocks) is not int
            or total_blocks <= 0
            or type(source_every) is not int
            or source_every < 2
            or total_blocks % source_every
            or type(seed) is not int
            or seed < 0
        ):
            raise ValueError('Invalid fixed mixture budget or seed')
        if not len(replay) or not len(source):
            raise ValueError('Both source pools must be nonempty')
        for name in ['context_length', 'special_token_ids', 'ignore_index', 'vocab_size']:
            value = getattr(replay, name)
            if getattr(source, name) != value:
                raise ValueError('Incompatible source pools: ' + name)
            setattr(self, name, value)
        self.split = 'train'
        self.replay, self.source = replay, source
        self.source_blocks = total_blocks // source_every
        self.replay_blocks = total_blocks - self.source_blocks
        replay_indices = iter(_draw_blocks(len(replay), self.replay_blocks, seed))
        source_indices = iter(_draw_blocks(len(source), self.source_blocks, seed + 1))
        self.plan = tuple(
            ('source', next(source_indices)) if (i + 1) % source_every == 0 else ('replay', next(replay_indices))
            for i in range(total_blocks)
        )
        self.target_count = total_blocks * self.context_length
        self.plan_sha256 = hashlib.sha256(json.dumps(self.plan, separators=(',', ':')).encode()).hexdigest()
        self.replay_plan_sha256 = hashlib.sha256(
            json.dumps(
                [(i, j) for i, (kind, j) in enumerate(self.plan) if kind == 'replay'], separators=(',', ':')
            ).encode()
        ).hexdigest()

    def __len__(self):
        return len(self.plan)

    def exposure_summary(self):
        """Describe one complete planned epoch, not observed training progress.

        Distinct positions are block indices, not deduplicated story/content
        counts. Pools still need source and full-target-block validation.
        This reads only the plan and does not sample data or consume RNG.
        """
        result = {}
        for kind, pool in (('replay', self.replay), ('source', self.source)):
            visits = Counter(j for name, j in self.plan if name == kind)
            histogram = Counter(visits.values())
            unseen = len(pool) - len(visits)
            if unseen:
                histogram[0] = unseen
            presentations = sum(visits.values())
            result[kind] = dict(
                pool_blocks=len(pool),
                planned_block_presentations=presentations,
                distinct_block_positions=len(visits),
                unseen_blocks=unseen,
                min_presentations_per_pool_block=min(histogram),
                max_presentations_per_pool_block=max(histogram),
                block_visit_histogram=dict(sorted(histogram.items())),
                planned_target_presentations=presentations * self.context_length,
                distinct_target_positions=len(visits) * self.context_length,
                pool_epoch_equivalents=presentations / len(pool),
            )
        return result

    def __getitem__(self, index):
        kind, position = self.plan[index]
        row = (self.replay if kind == 'replay' else self.source)[position]
        if (
            row['input_ids'].numel() != self.context_length
            or row['targets'].numel() != self.context_length
            or bool((row['targets'] == self.ignore_index).any())
        ):
            raise ValueError('Mixture source is not a full target block')
        return row
