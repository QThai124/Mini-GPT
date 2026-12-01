"""Diagnostic context interventions; never a source of training examples."""


def paired_name_contexts(prefix, first, original_pair, replacement_first, second_a, second_b):
    """Change a previously repeated two-token label, withholding its last token.

    The final prefix token starts the label's second occurrence. Two contexts
    differ only in the second token at the earlier occurrence. This measures
    token-pattern transfer, not semantic role understanding or text quality.
    """
    original_pair = list(original_pair)
    if len(original_pair) != 2 or len(prefix) > 256 or first < 1:
        raise ValueError('Invalid diagnostic shape')
    if first + 10 > len(prefix) or prefix[first:first+2] != original_pair or prefix[-1] != original_pair[0]:
        raise ValueError('Missing separated repeated label')
    if any(token < 3 for token in [replacement_first, second_a, second_b]):
        raise ValueError('Special tokens are not label tokens')
    if len({replacement_first, second_a, second_b}) != 3:
        raise ValueError('Replacement tokens must differ')
    if set([replacement_first, second_a, second_b]) & set(prefix):
        raise ValueError('Replacement label already occurs in the context')
    result=[]
    for target in [second_a, second_b]:
        ids=list(prefix)
        ids[first:first+2]=[replacement_first,target]
        ids[-1]=replacement_first
        result.append(ids)
    if [i for i,(a,b) in enumerate(zip(*result)) if a != b] != [first+1]:
        raise AssertionError('Intervention changed unrelated tokens')
    return result
