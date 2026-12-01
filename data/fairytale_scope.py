"""Story identity and source-category checks for the assignment data scope."""
import hashlib
from urllib.parse import urlsplit
from data.continuation_quality import normalized

ALLOWED_TYPES = frozenset({'Truyện cổ tích Việt Nam', 'Truyện cổ tích Thế giới'})


def source_eligible(row):
    metadata = row.get('metadata')
    if not isinstance(metadata, dict) or metadata.get('type') not in ALLOWED_TYPES:
        return False
    url = urlsplit(metadata.get('url', ''))
    return (url.scheme == 'https' and url.hostname == 'truyencotich.top'
            and url.path.startswith('/doc-truyen/')
            and isinstance(row.get('title'), str) and bool(row['title'].strip())
            and isinstance(row.get('content'), str) and bool(row['content'].strip()))


def title_key(title):
    key = normalized(title)
    for prefix in ['truyện cổ tích việt nam ', 'truyện cổ tích thế giới ', 'truyện cổ tích ']:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return key


def story_groups(rows, span_function):
    """Connect complete stories sharing a title, URL, or a protected text span.

    Split only after grouping. Transitive duplicates stay together; row order
    does not determine the final group identifier.
    """
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen = {}
    for i, row in enumerate(rows):
        keys = [('title', title_key(row['title'])), ('url', row['metadata']['url'])]
        keys.extend(('span', span) for span in span_function(row['content']))
        for key in keys:
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    members = {}
    for i, row in enumerate(rows):
        members.setdefault(find(i), []).append(row['metadata']['url'])
    names = {i: hashlib.sha256('\n'.join(sorted(set(urls))).encode()).hexdigest()
             for i, urls in members.items()}
    return [names[find(i)] for i in range(len(rows))]
