"""Next-token distribution under the same logit processing as generation.

``next_token_probabilities`` repeats the first step of
``evaluate.generation.generate``: trailing-space healing, subject contrast,
the repetition penalty, the n-gram ban, the BOS/PAD masks, the word-separator mask, the UTF-8
constraint, then temperature, top-k and top-p. Tests compare it with
``generate`` so the two cannot drift apart silently.
"""

from dataclasses import asdict

import torch

from .generation import contrast_ids, filter_logits, repetition_logits, subject_contrast_scores
from .utf8 import UTF8Constraint, byte_level_tokens


@torch.no_grad()
def next_token_probabilities(model, tokenizer, prompt, config, *, special_ids, device="cpu"):
    """Return the raw (T=1) and processed probabilities of the first new token.

    ``processed`` is the distribution ``generate`` samples from; with
    ``config.greedy`` generation takes ``greedy_token`` (its arg-max) instead.
    """
    device = torch.device(device)
    bos, eos, pad = (special_ids[key] for key in ("<bos>", "<eos>", "<pad>"))
    original_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    prompt_ids = original_ids
    model_prompt = prompt
    healed_spaces = 0
    space_tokens = None
    if config.heal_trailing_space and prompt.endswith(" "):
        core = prompt.rstrip(" ")
        if core and not core[-1].isspace():
            healed_spaces = len(prompt) - len(core)
            model_prompt = core
            prompt_ids = tokenizer.encode(core, add_special_tokens=False).ids
            space_tokens = torch.tensor(
                [raw.startswith(b" ") for raw in byte_level_tokens(tokenizer)], dtype=torch.bool, device=device
            )
            space_tokens[eos] = True
    if not set(original_ids + prompt_ids).isdisjoint((bos, eos, pad)):
        raise ValueError("Prompt must encode control-token spellings as ordinary text")
    model_context = getattr(getattr(model, "config", None), "context_length", config.context_length)
    if config.context_length > model_context:
        raise ValueError("Generation context exceeds model context")
    null_ids = contrast_ids(tokenizer, model_prompt, config, (bos, eos, pad))
    sequence = [bos, *prompt_ids]
    window = sequence[-config.context_length :]
    was_training = model.training
    model.eval()
    try:
        x = torch.tensor([window], dtype=torch.long, device=device)
        if config.use_kv_cache:
            from .gpt_cache import GPTDecodeCache

            logits = GPTDecodeCache(model, config.context_length).forward(x)[0].float()
        else:
            logits = model(x)[0, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite generation logits")
        raw = torch.softmax(logits, dim=-1)
        if null_ids is not None:
            null = torch.tensor([[bos, *null_ids][-config.context_length :]], dtype=torch.long, device=device)
            null_logits = model(null)[0, -1].float()
            if not torch.isfinite(null_logits).all():
                raise ValueError("Non-finite generation logits")
            logits = subject_contrast_scores(
                logits, null_logits, config.subject_contrast, config.subject_contrast_floor
            )
        # No token has been generated yet, so a "generated" scope penalises nothing.
        values = repetition_logits(logits, sequence[1:], config, [] if config.repetition_scope == "generated" else None)
        values[bos] = values[pad] = -torch.inf
        if space_tokens is not None:
            values.masked_fill_(~space_tokens, -torch.inf)
        if config.valid_utf8:
            utf8 = UTF8Constraint(tokenizer)
            allowed = torch.tensor(
                utf8.allowed(remaining_tokens=config.max_new_tokens), dtype=torch.bool, device=device
            )
            values.masked_fill_(~allowed, -torch.inf)
            if not utf8.complete:
                values[eos] = -torch.inf
        values = filter_logits(values, config)
        greedy_token = int(values.argmax())
        processed = torch.softmax(values, dim=-1)
    finally:
        model.train(was_training)
    return {
        "raw": raw,
        "processed": processed,
        "greedy_token": greedy_token,
        "model_prompt": model_prompt,
        "healed_ascii_spaces": healed_spaces,
        "context_tokens": len(window),
        "context_truncated": len(sequence) > config.context_length,
    }


def entropy_nats(probabilities):
    p = probabilities.double()
    p = p[p > 0]
    return float(-(p * p.log()).sum())


def _ranks(probabilities):
    order = torch.argsort(probabilities, descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, order.numel() + 1, device=order.device)
    return ranks


def token_label(raw_bytes, token_id, special_names):
    """Readable token text; ``partial`` marks bytes that are not complete UTF-8."""
    if token_id in special_names:
        return special_names[token_id], False
    try:
        return raw_bytes.decode("utf-8"), False
    except UnicodeDecodeError:
        return raw_bytes.decode("utf-8", errors="replace"), True


def next_token_distribution(model, tokenizer, prompt, config, *, special_ids, device="cpu", top=10):
    """JSON-ready summary: the ``top`` tokens by processed and by raw probability.

    Rows are the union of both lists, ordered by processed probability then
    raw probability; the token greedy decoding would choose comes first.
    """
    if type(top) is not int or not 1 <= top <= 100:
        raise ValueError("top must be an integer from 1 to 100")
    result = next_token_probabilities(model, tokenizer, prompt, config, special_ids=special_ids, device=device)
    raw, processed, chosen = result["raw"].cpu(), result["processed"].cpu(), result["greedy_token"]
    raw_ranks, processed_ranks = _ranks(raw), _ranks(processed)
    available = processed > 0
    ids = set(torch.topk(raw, min(top, raw.numel())).indices.tolist())
    ids |= {i for i in torch.topk(processed, min(top, int(available.sum()))).indices.tolist()}
    ids.add(chosen)
    rows = sorted(ids, key=lambda i: (i != chosen, -float(processed[i]), -float(raw[i]), i))
    token_bytes = byte_level_tokens(tokenizer)
    special_names = {value: key for key, value in special_ids.items()}
    tokens = []
    for token_id in rows:
        text, partial = token_label(token_bytes[token_id], token_id, special_names)
        tokens.append(
            {
                "token_id": token_id,
                "text": text,
                "partial_utf8": partial,
                "special": token_id in special_names,
                "raw_probability": float(raw[token_id]),
                "raw_rank": int(raw_ranks[token_id]),
                "processed_probability": float(processed[token_id]),
                "processed_rank": int(processed_ranks[token_id]) if available[token_id] else None,
                "greedy_choice": token_id == chosen,
            }
        )
    return {
        "prompt": prompt,
        "model_prompt": result["model_prompt"],
        "healed_ascii_spaces": result["healed_ascii_spaces"],
        "context_tokens": result["context_tokens"],
        "context_truncated": result["context_truncated"],
        "config": asdict(config),
        "selection": "argmax" if config.greedy else "sampling",
        "greedy_token_id": chosen,
        "raw_entropy_nats": entropy_nats(raw),
        "processed_entropy_nats": entropy_nats(processed),
        "processed_support": int(available.sum()),
        "raw_mass_removed": float(raw[~available].double().sum()),
        "tokens": tokens,
    }


def format_distribution(result):
    """Plain-text table for terminals."""
    lines = [
        f"Token tiếp theo sau: {result['model_prompt']!r}"
        + (f" (đã bỏ {result['healed_ascii_spaces']} dấu cách cuối)" if result["healed_ascii_spaces"] else ""),
        f"Entropy thô (T=1): {result['raw_entropy_nats']:.3f} nat · sau xử lý: "
        f"{result['processed_entropy_nats']:.3f} nat · còn {result['processed_support']} token · "
        f"xác suất thô bị loại: {result['raw_mass_removed']:.1%}",
        f"{'Hạng thô':>8} {'Thô T=1':>9} {'Sau xử lý':>10}  Token",
    ]
    chosen = " ← greedy chọn" if result["selection"] == "argmax" else " ← cao nhất sau xử lý"
    for row in result["tokens"]:
        mark = chosen if row["greedy_choice"] else ""
        lines.append(
            f"{row['raw_rank']:>8} {row['raw_probability']:>9.2%} {row['processed_probability']:>10.2%}  "
            f"{display_token(row)}{mark}"
        )
    return "\n".join(lines)


def display_token(row):
    """Show separators that would otherwise be invisible."""
    if row["special"]:
        return row["text"]
    text = row["text"].replace("\n", "↵").replace("\t", "⇥")
    if text.startswith(" "):
        text = "␣" + text[1:]
    return text + (" (một phần ký tự UTF-8)" if row["partial_utf8"] else "")
