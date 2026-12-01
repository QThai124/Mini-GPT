"""Right-padded greedy decoding with individual absolute positions and UTF-8 state.

No retrieval, arithmetic engine, answer lookup or prompt rewrite is used here.
Unlike the legacy windowed generator, this evaluator never drops prompt tokens.
"""
import torch
from evaluate.utf8 import UTF8Constraint


@torch.no_grad()
def greedy_batch(model, tokenizer, prompts, *, special_ids, context_length, max_new_tokens=112, device='cpu'):
    if not prompts:
        return []
    bos, eos, pad = (special_ids[k] for k in ('<bos>', '<eos>', '<pad>'))
    sequences = [[bos, *tokenizer.encode(p, add_special_tokens=False).ids] for p in prompts]
    if any(len(s) > context_length or not set(s[1:]).isdisjoint((bos, eos, pad)) for s in sequences):
        raise ValueError('Prompt too long or contains reserved IDs')
    if context_length > model.config.context_length:
        raise ValueError('Requested context exceeds model context')
    constraints = [UTF8Constraint(tokenizer) for _ in sequences]
    generated = [[] for _ in sequences]
    stops = [None] * len(sequences)
    limits = [min(max_new_tokens, context_length - len(s) + 1) for s in sequences]
    masks = {}
    previous = model.training
    model.eval()
    try:
        for step in range(max(limits)):
            active = [i for i, stop in enumerate(stops) if stop is None]
            if not active:
                break
            width = max(len(sequences[i]) for i in active)
            inputs = torch.full((len(active), width), pad, device=device, dtype=torch.long)
            for row, index in enumerate(active):
                inputs[row, :len(sequences[index])] = torch.tensor(sequences[index], device=device)
            all_logits = model(inputs)
            for row, index in enumerate(active):
                logits = all_logits[row, len(sequences[index])-1].float().clone()
                if not torch.isfinite(logits).all():
                    raise ValueError('Non-finite generation logits')
                state = constraints[index]
                final = step == limits[index] - 1
                remaining = limits[index] - step
                key = (state.decoder.getstate()[0], min(remaining, 4) if state.full_byte_coverage else remaining)
                if key not in masks:
                    masks[key] = torch.tensor(state.allowed(remaining_tokens=remaining), dtype=torch.bool, device=device)
                logits.masked_fill_(~masks[key], -torch.inf)
                logits[bos] = logits[pad] = -torch.inf
                if not state.complete:
                    logits[eos] = -torch.inf
                if not torch.isfinite(logits).any():
                    raise ValueError('No valid token')
                token = int(logits.argmax())
                if token == eos:
                    stops[index] = 'eos'
                else:
                    sequences[index].append(token)
                    generated[index].append(token)
                    state.accept(token)
                    if final:
                        stops[index] = 'context_limit' if limits[index] < max_new_tokens else 'max_new_tokens'
        results = []
        for index, p in enumerate(prompts):
            encoded = tokenizer.encode(p, add_special_tokens=False).ids
            prefix = tokenizer.decode(encoded)
            full = tokenizer.decode(encoded + generated[index])
            if not full.startswith(prefix):
                raise ValueError('Decoded prompt changed')
            results.append(dict(continuation=full[len(prefix):], new_token_ids=generated[index], stop=stops[index]))
        return results
    finally:
        model.train(previous)
