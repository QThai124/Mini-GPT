"""Experimental sequence repetition penalty; no decoding-time output repair.

Inspired by Welleck et al., https://arxiv.org/abs/1908.04319.
This implementation uses non-overlapping repeated token n-grams in generated
continuations only. It does not penalize repeated words in reference prose.
"""

import torch


def repeated_ngram_mask(tokens, ngram_size):
    """Mark the later occurrence, never the first or an overlapping occurrence."""
    if not isinstance(ngram_size, int) or isinstance(ngram_size, bool) or ngram_size < 1:
        raise ValueError('ngram_size must be a positive integer')
    mask = [False] * len(tokens)
    first = {}
    for start in range(len(tokens) - ngram_size + 1):
        gram = tuple(tokens[start : start + ngram_size])
        if gram in first and first[gram] + ngram_size <= start:
            mask[start : start + ngram_size] = [True] * ngram_size
        first.setdefault(gram, start)
    return mask


def unlikelihood_loss(logits, targets, mask):
    """Stable sum of -log(1-p(target)) over selected negative tokens.

    Log-sum-exp of the complement avoids a probability clamp with zero gradient
    when a repeated token has probability rounded to one in FP32/BF16.
    """
    if logits.ndim != 3 or targets.shape != logits.shape[:2] or mask.shape != targets.shape:
        raise ValueError('Expected logits[B,T,V] and targets/mask[B,T]')
    if targets.dtype != torch.long or mask.dtype != torch.bool or logits.shape[-1] < 2:
        raise ValueError('Invalid target/mask dtype or vocabulary')
    count = int(mask.sum())
    if not count:
        return logits.sum() * 0, 0
    values = logits[mask].float()
    selected = targets[mask]
    if bool(((selected < 0) | (selected >= logits.shape[-1])).any()):
        raise ValueError('Negative token outside vocabulary')
    complement = values.scatter(1, selected[:, None], -torch.inf)
    losses = torch.logsumexp(values, dim=-1) - torch.logsumexp(complement, dim=-1)
    return losses.sum(), count


@torch.no_grad()
def greedy_training_continuations(model, input_ids, *, prefix_length, continuation_length, batch_size, special_ids):
    """Decode train prefixes, excluding padded or EOS-crossing prefixes.

    Caller controls autocast. Greedy generation is detached; gradients are later
    recomputed on these sequences. Finished rows receive padding, never new text.
    """
    if min(prefix_length, continuation_length, batch_size) < 1:
        raise ValueError('Prefix, continuation and batch sizes must be positive')
    if prefix_length + continuation_length > model.config.context_length:
        raise ValueError('Generated sequence exceeds context')
    bos, eos, pad = (special_ids[k] for k in ('<bos>', '<eos>', '<pad>'))
    if input_ids.ndim != 2 or input_ids.dtype != torch.long:
        raise ValueError('Expected integer input_ids[B,T]')
    if input_ids.shape[1] < prefix_length:
        return None, []
    prefix = input_ids[:, :prefix_length]
    valid = ~((prefix == pad) | (prefix == eos)).any(dim=1)
    if prefix_length > 1:
        valid &= ~(prefix[:, 1:] == bos).any(dim=1)
    sequence = prefix[valid][:batch_size].clone()
    if not len(sequence):
        return None, []
    previous = model.training
    model.eval()
    lengths = torch.full((len(sequence),), prefix_length, dtype=torch.long, device=sequence.device)
    active = torch.ones(len(sequence), dtype=torch.bool, device=sequence.device)
    try:
        for _ in range(continuation_length):
            logits = model(sequence)[:, -1].float().clone()
            if not bool(torch.isfinite(logits).all()):
                raise ValueError('Non-finite logits in training continuation')
            logits[:, bos] = logits[:, pad] = -torch.inf
            token = logits.argmax(dim=-1)
            token = torch.where(active, token, pad)
            sequence = torch.cat((sequence, token[:, None]), dim=1)
            lengths += active.long()
            active &= token != eos
            if not bool(active.any()):
                break
    finally:
        model.train(previous)
    return sequence, lengths.cpu().tolist()


def sequence_penalty(model, input_ids, *, prefix_length, continuation_length, batch_size, ngram_size, special_ids):
    """Generate negatives and return their differentiable loss plus accounting."""
    # A no-grad forward must not populate the surrounding autocast weight cache:
    # PyTorch 2.10 can then reuse detached casts in the gradient-bearing forward.
    # Preserve the caller's precision, but keep generated negatives out of that cache.
    device_type = input_ids.device.type
    with torch.autocast(
        device_type=device_type,
        enabled=torch.is_autocast_enabled(device_type),
        dtype=torch.get_autocast_dtype(device_type),
        cache_enabled=False,
    ):
        sequence, lengths = greedy_training_continuations(
            model,
            input_ids,
            prefix_length=prefix_length,
            continuation_length=continuation_length,
            batch_size=batch_size,
            special_ids=special_ids,
        )
    if sequence is None:
        return None, dict(prefixes=0, generated_tokens=0, negative_tokens=0)
    mask = torch.zeros_like(sequence, dtype=torch.bool)
    generated = 0
    for row, length in enumerate(lengths):
        tokens = sequence[row, prefix_length:length].detach().cpu().tolist()
        if tokens and tokens[-1] == special_ids['<eos>']:
            tokens = tokens[:-1]
        generated += len(tokens)
        marks = repeated_ngram_mask(tokens, ngram_size)
        mask[row, prefix_length : prefix_length + len(marks)] = torch.tensor(marks, device=mask.device)
    negative = int(mask.sum())
    counts = dict(prefixes=len(lengths), generated_tokens=generated, negative_tokens=negative)
    if not negative:
        return None, counts
    # Use the caller's training mode for the differentiable pass, just like MLE.
    # Optimizing MLE with dropout and UL without dropout allowed the E11 model
    # to separate the two modes: low training NLL but severely worse eval NLL.
    # Greedy negatives still use eval mode, then restore the caller's mode.
    logits = model(sequence[:, :-1])
    total, count = unlikelihood_loss(logits, sequence[:, 1:], mask[:, 1:])
    assert count == negative
    # Normalize over generated positions, not only repeats, so sparse repeats
    # do not get the same aggregate weight as a completely degenerate sample.
    return total / generated, counts
