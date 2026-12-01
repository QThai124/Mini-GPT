"""Whole-group admission after normalized full-window duplicate checks."""
import hashlib
from data.continuation_quality import normalized


def text_key(text):
    return hashlib.sha256(normalized(text).encode()).digest()


def admit_groups(existing, groups):
    seen = {text_key(row['text']) for row in existing}
    if len(seen) != len(existing):
        raise ValueError('Existing corpus already contains duplicate windows')
    kept, rejected = [], []
    for group_id, rows in groups:
        keys = [text_key(row['text']) for row in rows]
        if len(set(keys)) != len(keys) or any(key in seen for key in keys):
            rejected.append(group_id)
            continue
        seen.update(keys)
        kept.extend(rows)
    return kept, rejected
