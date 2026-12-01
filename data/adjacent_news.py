"""Restore context only between already accepted adjacent source spans."""
import copy
import hashlib


def join_adjacent_news(rows, normalized_source, token_length, *, max_targets=256):
    """Keep every input span exactly once; never bridge any omitted source text.

    ``token_length`` counts content tokens. One EOS target is reserved. Original
    long paragraphs remain unchanged; a newly joined record must fit the budget.
    The caller must verify the raw source file and inherited split provenance.
    """
    if not rows:
        return []
    if type(max_targets) is not int or max_targets < 2:
        raise ValueError('Invalid target budget')
    ordered = sorted(rows, key=lambda row: row['source_span'][0])
    identity = ('article_id', 'group_id', 'split', 'source', 'source_revision',
                'source_content_sha256', 'raw_file', 'raw_row', 'metadata')
    first = ordered[0]
    digest = hashlib.sha256(normalized_source.encode('utf-8')).hexdigest()
    if first['source_content_sha256'] != digest:
        raise ValueError('Normalized source checksum differs')
    seen = set()
    end_before = -1
    for row in ordered:
        if any(row.get(key) != first.get(key) for key in identity):
            raise ValueError('Cannot join different source identities or splits')
        start, end = row['source_span']
        if row['id'] in seen or not 0 <= start < end <= len(normalized_source) or start < end_before:
            raise ValueError('Duplicate, overlapping or invalid source spans')
        if normalized_source[start:end] != row['text']:
            raise ValueError('Accepted text is not the exact source slice')
        seen.add(row['id'])
        end_before = end

    result = []
    current = None
    for row in ordered:
        start, end = row['source_span']
        if current is not None:
            left, previous_end = current['source_span']
            candidate = normalized_source[left:end]
            gap = normalized_source[previous_end:start]
            if gap == ' ' and token_length(candidate) + 1 <= max_targets:
                current['text'] = candidate
                current['source_span'][1] = end
                current['parent_ids'].append(row['id'])
                current['parent_spans'].append(list(row['source_span']))
                current['id'] = f"news-joined-{row['article_id']}-{left}"
                continue
        current = copy.deepcopy(row)
        current['parent_ids'] = [row['id']]
        current['parent_spans'] = [list(row['source_span'])]
        current['extraction'] = 'Exact adjacent accepted source spans; no omitted text crossed or introduced.'
        result.append(current)
    assert sum(len(row['parent_ids']) for row in result) == len(rows)
    return result
