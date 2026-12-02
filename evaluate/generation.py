"""Single-prompt sampling with an independent generator and explicit filters."""

from dataclasses import asdict, dataclass
import math

import torch

from .utf8 import UTF8Constraint, byte_level_tokens


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 48
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 42
    greedy: bool = False
    context_length: int = 128
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    valid_utf8: bool = False
    use_kv_cache: bool = False
    heal_trailing_space: bool = False
    # Tokens seen by repetition_penalty: "sequence" (prompt and generated, the
    # original behaviour) or "generated" (new tokens only). The n-gram ban
    # always checks the whole sequence.
    repetition_scope: str = "sequence"
    # Stop once a sentence is complete: a new token that starts with a space
    # or line break follows a token ending in . ! ? or an ellipsis. The new
    # token is not kept, so "3.5" or "1.000" never stops mid-number. A line
    # break after any text also stops. Off by default for evaluation.
    stop_at_sentence_end: bool = False

    def __post_init__(self):
        if not isinstance(self.max_new_tokens, int) or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not isinstance(self.top_k, int) or self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid top-k/top-p")
        if not isinstance(self.context_length, int) or self.context_length < 1:
            raise ValueError("context_length must be positive")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty < 1:
            raise ValueError("repetition_penalty must be finite and >= 1")
        if type(self.no_repeat_ngram_size) is not int or self.no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size must be a nonnegative integer")
        if type(self.valid_utf8) is not bool:
            raise ValueError("valid_utf8 must be boolean")
        if type(self.use_kv_cache) is not bool:
            raise ValueError("use_kv_cache must be boolean")
        if type(self.heal_trailing_space) is not bool:
            raise ValueError("heal_trailing_space must be boolean")
        if self.repetition_scope not in ("sequence", "generated"):
            raise ValueError("repetition_scope must be 'sequence' or 'generated'")
        if type(self.stop_at_sentence_end) is not bool:
            raise ValueError("stop_at_sentence_end must be boolean")


def repetition_logits(logits, sequence, config, penalized=None):
    """Apply the repetition penalty to ``penalized`` (default: ``sequence``)
    and the no-repeat n-gram ban to ``sequence``."""
    values = logits.clone()
    penalized = sequence if penalized is None else penalized
    if config.repetition_penalty != 1.0 and penalized:
        indices = torch.tensor(sorted(set(penalized)), device=values.device, dtype=torch.long)
        selected = values[indices]
        values[indices] = torch.where(selected < 0, selected * config.repetition_penalty,
                                     selected / config.repetition_penalty)
    size = config.no_repeat_ngram_size
    if size and len(sequence) >= size - 1:
        prefix = tuple(sequence[-(size - 1):]) if size > 1 else ()
        banned = {sequence[i + size - 1] for i in range(len(sequence) - size + 1)
                  if tuple(sequence[i:i + size - 1]) == prefix}
        if banned:
            values[list(banned)] = -torch.inf
    return values


def filter_logits(logits, config):
    values = logits.float().clone() / config.temperature
    if values.ndim != 1 or torch.isnan(values).any() or torch.isposinf(values).any():
        raise ValueError("Expected one finite logit vector (negative infinity masks are allowed)")
    if config.top_k > values.numel():
        raise ValueError("top_k exceeds vocabulary size")
    if config.top_k:
        # Keep exactly k positions even if logits tie at the cutoff.
        keep = torch.topk(values, config.top_k).indices
        selected = torch.full_like(values, -torch.inf)
        selected[keep] = values[keep]
        values = selected
    if config.top_p < 1:
        sorted_values, indices = torch.sort(values, descending=True)
        cumulative = torch.softmax(sorted_values, dim=-1).cumsum(dim=-1)
        remove = cumulative > config.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        values[indices[remove]] = -torch.inf
    if not torch.isfinite(values).any():
        raise ValueError("Sampling has no available tokens")
    return values


@torch.no_grad()
def generate(model, tokenizer, prompt, config, *, special_ids, device="cpu", cancel_event=None):
    device = torch.device(device)
    bos, eos, pad = (special_ids[key] for key in ("<bos>", "<eos>", "<pad>"))
    original_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    prompt_ids = original_ids
    model_prompt = prompt
    healed_spaces = 0
    space_tokens = None
    if config.heal_trailing_space and prompt.endswith(" "):
        core = prompt.rstrip(" ")
        # Preserve empty input, line breaks and indentation. Only heal the
        # ordinary word separator after a non-whitespace character.
        if core and not core[-1].isspace():
            healed_spaces = len(prompt) - len(core)
            model_prompt = core
            prompt_ids = tokenizer.encode(core, add_special_tokens=False).ids
            space_tokens = torch.tensor([raw.startswith(b" ") for raw in byte_level_tokens(tokenizer)],
                                        dtype=torch.bool, device=device)
            space_tokens[eos] = True
    if not set(original_ids + prompt_ids).isdisjoint((bos, eos, pad)):
        raise ValueError("Prompt must encode control-token spellings as ordinary text")
    raw_tokens = byte_level_tokens(tokenizer) if config.stop_at_sentence_end else None
    model_context = getattr(getattr(model, "config", None), "context_length", config.context_length)
    if config.context_length > model_context:
        raise ValueError("Generation context exceeds model context")
    generator = torch.Generator(device=device).manual_seed(config.seed)
    utf8 = UTF8Constraint(tokenizer) if config.valid_utf8 else None
    sequence, generated, stop = [bos, *prompt_ids], [], "max_new_tokens"
    was_training = model.training
    model.eval()
    try:
        cache = None
        if config.use_kv_cache:
            from .gpt_cache import GPTDecodeCache
            cache = GPTDecodeCache(model, config.context_length)
        for position in range(config.max_new_tokens):
            if cancel_event is not None and cancel_event.is_set() and (utf8 is None or utf8.complete):
                stop = "cancelled"
                break
            if cache is None:
                x = torch.tensor([sequence[-config.context_length:]], dtype=torch.long, device=device)
                logits = model(x)[0, -1].float()
            else:
                if cache.length == 0 or len(sequence) > config.context_length:
                    cache.reset()
                    inputs = sequence[-config.context_length:]
                else:
                    inputs = sequence[cache.length:]
                x = torch.tensor([inputs], dtype=torch.long, device=device)
                logits = cache.forward(x)[0].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite generation logits")
            logits = repetition_logits(logits, sequence[1:], config,
                                       generated if config.repetition_scope == "generated" else None)
            logits[bos] = logits[pad] = -torch.inf
            if position == 0 and space_tokens is not None:
                # Byte BPE normally merges a separator with the following
                # word. Condition the first new token on that separator,
                # instead of feeding a detached space token to the model.
                logits.masked_fill_(~space_tokens, -torch.inf)
            if utf8 is not None:
                allowed = torch.tensor(utf8.allowed(remaining_tokens=config.max_new_tokens - position),
                                       dtype=torch.bool, device=device)
                logits.masked_fill_(~allowed, -torch.inf)
                if not utf8.complete:
                    logits[eos] = -torch.inf
            values = filter_logits(logits, config)
            token = int(values.argmax()) if config.greedy else int(torch.multinomial(
                torch.softmax(values, dim=-1), 1, generator=generator))
            if token == eos:
                stop = "eos"
                break
            if raw_tokens is not None and generated and (utf8 is None or utf8.complete):
                head = raw_tokens[token]
                # Closing quotes and brackets may be separate tokens after "!".
                last = b"".join(raw_tokens[t] for t in generated[-4:]).decode("utf-8", "ignore").rstrip("\"')”’")
                if head.startswith(b"\n") or (head.startswith(b" ") and last.endswith((".", "!", "?", "…"))):
                    stop = "sentence_end"
                    break
            generated.append(token)
            sequence.append(token)
            if utf8 is not None:
                utf8.accept(token)
        normalized_model_prompt = tokenizer.decode(prompt_ids)
        model_text = tokenizer.decode(prompt_ids + generated)
        if not model_text.startswith(normalized_model_prompt):
            raise ValueError("Decoded output did not preserve the normalized prompt")
        continuation = model_text[len(normalized_model_prompt):]
        normalized_prompt = tokenizer.decode(original_ids)
        boundary = {}
        if healed_spaces:
            if continuation:
                if not continuation.startswith(" "):
                    raise ValueError("Healed generation did not preserve the required word separator")
                continuation = continuation[1:]
            boundary = {"prompt_boundary": {"healed_ascii_spaces": healed_spaces,
                         "model_prompt": model_prompt, "normalized_model_prompt": normalized_model_prompt,
                         "decoded_model_text": model_text}}
        full_text = normalized_prompt + continuation
        return {"prompt": prompt, "normalized_prompt": normalized_prompt, "config": asdict(config),
                "new_token_ids": generated, "stop": stop,
                "continuation": continuation, "text": full_text, **boundary}
    finally:
        model.train(was_training)
