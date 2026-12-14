"""Fixed target-budget packing for controlled continuation-data comparisons."""

from data.next_token_dataset import NextTokenDataset


class PackedContinuationDataset(NextTokenDataset):
    """Pack complete source encodings, including BOS/EOS; drop final short block.

    Both comparison arms use the same policy. Context may cross documents;
    BOS/EOS explicitly delimit them. Evaluation remains document-local.
    """

    def __init__(
        self, split='train', project_root='.', *, manifest_path, full_batch_size=32, token_cache_directory=None
    ):
        if split != 'train':
            raise ValueError('Packing is training-only; evaluate document-local windows')
        super().__init__(split, project_root, manifest_path=manifest_path, token_cache_directory=token_cache_directory)
        available = len(self._token_ids) - 1
        self._windows = [
            (start, start + self.context_length + 1)
            for start in range(0, available - self.context_length + 1, self.context_length)
        ]
        if type(full_batch_size) != int or full_batch_size < 1:
            raise ValueError('Invalid full batch size')
        self._windows = self._windows[: len(self._windows) // full_batch_size * full_batch_size]
        self.target_count = len(self._windows) * self.context_length
        self.dropped_tail_targets = available - self.target_count
