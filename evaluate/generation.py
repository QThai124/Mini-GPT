"""Single-prompt sampling with an independent generator and explicit filters."""

from collections import Counter
from dataclasses import asdict, dataclass
import math
import re
import unicodedata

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
    # Subject-contrastive decoding for prompts of the form "<subject> là ...".
    # For the first ``subject_contrast_tokens`` new tokens the score of a token
    # is (1 + a) * log p(token | prompt) - a * log p(token | null prompt), where
    # the null prompt replaces the subject with "Nó" (see ``contrast_prompt``)
    # and a = ``subject_contrast``. Only tokens with p >= floor * max p under
    # the real prompt stay available. Words that any subject would get, such as
    # the openings of stub articles, lose; words that depend on the subject
    # win. 0 turns it off. Prompts without a subject are never changed.
    subject_contrast: float = 0.0
    subject_contrast_tokens: int = 4
    subject_contrast_floor: float = 0.2
    # Decoding with a context passage (see ``generate``); none of these acts without one.
    # passage_contrast a: every new token is scored (1 + a) * log p(token | passage, prompt)
    # - a * log p(token | prompt), among tokens with p >= passage_contrast_floor * max p
    # given the passage, so words the passage makes likely gain over what the
    # model would write without it. 0 turns it off.
    # passage_numbers: a number in the continuation (digits, with "." or "," between
    # digit groups) must be one that the passage or the prompt contains;
    # passage_number_words: and it must follow the same word there ("năm 1756",
    # not "thế kỷ 1756"). passage_claims: no superlative ("lớn nhất"), "đầu tiên",
    # "một trong" (one of) or "một trong những" / "một trong các" that the passage
    # does not have.
    # Three rules for a model that copies from the passage:
    # passage_ngrams: the n-gram ban lets a token through while the new tokens
    # hold that n-gram fewer times than the passage does, so a name or phrase
    # that the prompt already used can be written the way the passage writes
    # it, once; every other repeat stays banned.
    # passage_number_context k: after k tokens that stand in the passage before
    # a token with a digit, a token with a digit must be one that follows those
    # k tokens there ("khoảng 200-250 loài", not "khoảng 300-250 loài"). 0 turns
    # it off.
    # passage_follow b: when the last three tokens stand together in the passage,
    # b is added to the score of the tokens that follow them there, so a word,
    # name or number of the sentence being copied is not swapped for a likelier
    # one. Not at a step where the model's own choice ends the sentence: how
    # much to copy stays the model's call. 0 turns it off.
    # passage_follow_place: when those three tokens stand at several places of
    # the passage ("từ Đại học" twice in one sentence), only the place counts
    # where the text matches the passage over the longest stretch, read
    # backwards from the last token: the place the text is copying from. Without
    # it a copy may jump between two places and join two halves of a sentence.
    passage_contrast: float = 0.0
    passage_contrast_floor: float = 0.1
    passage_numbers: bool = False
    passage_number_words: bool = False
    passage_claims: bool = False
    passage_ngrams: bool = False
    passage_number_context: int = 0
    passage_follow: float = 0.0
    passage_follow_place: bool = False
    # beam_width k > 1: ``generate_beam`` keeps the k best texts at every step instead of the one best token.
    # Used only without a context passage, with greedy decoding and stop_at_sentence_end (see
    # inference.engine.InferenceEngine.complete); ``generate`` itself ignores it.
    beam_width: int = 0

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
        if (
            isinstance(self.subject_contrast, bool)
            or not isinstance(self.subject_contrast, (int, float))
            or not math.isfinite(self.subject_contrast)
            or self.subject_contrast < 0
        ):
            raise ValueError("subject_contrast must be finite and nonnegative")
        if type(self.subject_contrast_tokens) is not int or self.subject_contrast_tokens < 1:
            raise ValueError("subject_contrast_tokens must be a positive integer")
        if (
            isinstance(self.subject_contrast_floor, bool)
            or not isinstance(self.subject_contrast_floor, (int, float))
            or not 0 < self.subject_contrast_floor <= 1
        ):
            raise ValueError("subject_contrast_floor must be in (0, 1]")
        if (
            isinstance(self.passage_contrast, bool)
            or not isinstance(self.passage_contrast, (int, float))
            or not math.isfinite(self.passage_contrast)
            or self.passage_contrast < 0
        ):
            raise ValueError("passage_contrast must be finite and nonnegative")
        if (
            isinstance(self.passage_contrast_floor, bool)
            or not isinstance(self.passage_contrast_floor, (int, float))
            or not 0 < self.passage_contrast_floor <= 1
        ):
            raise ValueError("passage_contrast_floor must be in (0, 1]")
        if type(self.passage_numbers) is not bool:
            raise ValueError("passage_numbers must be boolean")
        if type(self.passage_number_words) is not bool:
            raise ValueError("passage_number_words must be boolean")
        if type(self.passage_claims) is not bool:
            raise ValueError("passage_claims must be boolean")
        if type(self.passage_ngrams) is not bool:
            raise ValueError("passage_ngrams must be boolean")
        if type(self.passage_number_context) is not int or self.passage_number_context < 0:
            raise ValueError("passage_number_context must be an integer >= 0")
        if (
            isinstance(self.passage_follow, bool)
            or not isinstance(self.passage_follow, (int, float))
            or not math.isfinite(self.passage_follow)
            or self.passage_follow < 0
        ):
            raise ValueError("passage_follow must be a finite number >= 0")
        if type(self.passage_follow_place) is not bool:
            raise ValueError("passage_follow_place must be boolean")
        if type(self.beam_width) is not int or self.beam_width < 0:
            raise ValueError("beam_width must be an integer >= 0")


NULL_SUBJECT = "Nó"
# " là" as a whole word: not the start of "làm", "lành" or "làng".
_COPULA = re.compile(r" là(?!\w)")


def contrast_prompt(prompt):
    """``prompt`` with its subject, the text before the first word "là", replaced by "Nó".

    None when the prompt has no such word or nothing but spaces before it.
    """
    match = _COPULA.search(prompt)
    if match is None or not prompt[: match.start()].strip():
        return None
    return NULL_SUBJECT + prompt[match.start() :]


def subject_contrast_scores(logits, null_logits, alpha, floor):
    """Contrast of the real and the null prompt; implausible tokens get -1e4.

    A large finite value instead of -inf keeps a token available when later
    filters (the n-gram ban) remove every plausible one.
    """
    expert = torch.log_softmax(logits.float(), dim=-1)
    score = (1 + alpha) * expert - alpha * torch.log_softmax(null_logits.float(), dim=-1)
    keep = expert >= expert.max() + math.log(floor)
    return torch.where(keep, score, torch.full_like(score, -1e4))


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_NUMBER_TAIL = re.compile(r"\d+(?:[.,]\d+)*[.,]?$")
_DIGITS = "0123456789"


_WORD_BEFORE = re.compile(r"([^\W\d_]+)\W{0,3}$")


def word_before(text):
    """The word of letters that ends ``text``, up to three other characters before its end, casefolded, or ""
    ("năm" for "sinh năm ", "ngày" for "(ngày ")."""
    found = _WORD_BEFORE.search(text[-40:])
    return found.group(1).casefold() if found else ""


def number_words(text):
    """(word before, number as written) for each number in ``text``: ("năm", "1756") in "sinh năm 1756"."""
    return [(word_before(text[: m.start()]), m.group()) for m in _NUMBER.finditer(text)]


# "nhất" that ends another word, not a superlative: "thống nhất" (unite), "hợp nhất" (merge).
NOT_SUPERLATIVE = {"thống", "hợp", "đồng", "chuyên", "nhất"}


def _has_phrase(text, phrase):
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


class ClaimConstraint:
    """Words that would complete a claim the passage does not make.

    A superlative is a word followed by "nhất" ("lớn nhất"); with it "đầu tiên"
    (first) and "một trong" (one of). The whole "một trong" frame is avoided
    when the passage lacks it, since any ending ("những", "số các", "ba") ranks
    the subject the same way; with the frame in the passage, "một trong những"
    / "một trong các" still needs one of those. Each claim ends in one word that
    the tokenizer writes as a single token after a space, so that token is
    avoided when the words before it would complete a claim absent from the
    passage. Comparison is on NFC text, case ignored.
    """

    def __init__(self, tokenizer, passage):
        self.passage = unicodedata.normalize("NFC", passage).casefold()

        def token(word):
            ids = tokenizer.encode(" " + word, add_special_tokens=False).ids
            return ids[0] if len(ids) == 1 else None

        self.nhat, self.tien, self.trong, self.nhung, self.cac = (
            token(w) for w in ("nhất", "tiên", "trong", "những", "các")
        )
        self.first = _has_phrase(self.passage, "đầu tiên")
        self.frame = _has_phrase(self.passage, "một trong")
        self.one_of = _has_phrase(self.passage, "một trong những") or _has_phrase(self.passage, "một trong các")

    def banned(self, written):
        """Token ids to avoid after the text ``written``."""
        text = unicodedata.normalize("NFC", written[-80:]).casefold()
        found = re.search(r"(\w+)$", text)
        if found is None:
            return set()
        last = found.group(1)
        banned = set()
        if last not in NOT_SUPERLATIVE and not _has_phrase(self.passage, last + " nhất"):
            banned.add(self.nhat)
        if last == "đầu" and not self.first:
            banned.add(self.tien)
        if last == "một" and not self.frame:
            banned.add(self.trong)
        if re.search(r"(?<!\w)một trong$", text) and not self.one_of:
            banned |= {self.nhung, self.cac}
        return banned - {None}


class NumberConstraint:
    """Tokens that would write a number the passage and prompt do not contain.

    A finished number must have the digits of an allowed one, so "1000" matches
    "1.000". A number still being written must be the start of an allowed one as
    written ("1." for "1.000"), or, without "." or ",", the start of its digits.
    Digits, "." and "," are ASCII, so token bytes are read one byte per
    character and the bytes of other letters never look like digits.
    """

    def __init__(self, tokenizer, text, *, same_word=False):
        # With ``same_word`` a number must also follow the word it follows in ``text`` (``number_words``).
        self.same_word = same_word
        self.by_word = {}
        for word, number in number_words(text):
            self.by_word.setdefault(word if same_word else None, []).append(number)
        self._sets = {}
        self.texts = [raw.decode("latin-1") for raw in byte_level_tokens(tokenizer)]
        # Tokens that can write or continue a number: any digit, or a leading separator.
        self.numeric = [
            i for i, text in enumerate(self.texts) if any(c in _DIGITS for c in text) or text[:1] in (".", ",")
        ]

    def sets(self, word):
        """(digits of allowed numbers, starts as written, starts of the digits) for a number after ``word``."""
        key = word if self.same_word else None
        if key not in self._sets:
            written = self.by_word.get(key, [])
            allowed = {re.sub(r"\D", "", number) for number in written}
            self._sets[key] = (
                allowed,
                {number[:i] for number in written for i in range(1, len(number) + 1)},
                {number[:i] for number in allowed for i in range(1, len(number) + 1)},
            )
        return self._sets[key]

    def open_number(self, number, rest="", word=None):
        """Whether ``number`` followed by ``rest`` ("", "." or ",") at the end of the text is fine so far: it can
        still become an allowed number, or it is one and the separator may end the sentence or the clause."""
        allowed, starts, digit_starts = self.sets(word)
        return (
            number + rest in starts
            or (not rest and number.isdigit() and number in digit_starts)
            or (rest != "" and re.sub(r"\D", "", number) in allowed)
        )

    def fits(self, text, before=""):
        """Whether the numbers of ``text``, read after ``before``, are allowed or can still become allowed."""
        for match in _NUMBER.finditer(text):
            word = word_before(before + text[: match.start()]) if self.same_word else None
            rest = text[match.end() :]
            if rest in ("", ".", ","):
                if not self.open_number(match.group(), rest, word):
                    return False
            elif re.sub(r"\D", "", match.group()) not in self.sets(word)[0]:
                return False
        return True

    def banned(self, written):
        """Token ids to avoid after the text ``written``, or None when the constraint cannot apply."""
        found = _NUMBER_TAIL.search(written[-40:])
        tail = found.group() if found else ""
        before = written[: len(written) - len(tail)]
        word = word_before(before) if self.same_word else None
        if tail and not (
            self.open_number(tail[:-1], tail[-1], word) if tail[-1] in ".," else self.open_number(tail, "", word)
        ):
            return None  # the prompt already has a number the passage lacks: nothing to keep consistent with
        ending = tail and re.sub(r"\D", "", tail) not in self.sets(word)[0]
        # Without an allowed number so far, every token that would end it here is out.
        banned = set(range(len(self.texts))) if ending else set()
        for i in self.numeric:
            if self.fits(tail + self.texts[i], before):
                banned.discard(i)
            else:
                banned.add(i)
        return banned


def contrast_ids(tokenizer, model_prompt, config, control_ids):
    """Token ids of the null prompt, or None when subject contrast does not apply."""
    if config.subject_contrast == 0:
        return None
    null_prompt = contrast_prompt(model_prompt)
    if null_prompt is None:
        return None
    ids = tokenizer.encode(null_prompt, add_special_tokens=False).ids
    if not set(ids).isdisjoint(control_ids):
        raise ValueError("Prompt must encode control-token spellings as ordinary text")
    return ids


# Tokens before the next one that say the text is copying the passage (passage_follow).
FOLLOW_CONTEXT = 3
_SENTENCE_END = (".", "!", "?", "…")


class PassageCopy:
    """The rules of ``GenerationConfig`` for copying from one context passage:
    ``passage_ngrams``, ``passage_number_context``, ``passage_follow`` and ``passage_follow_place``."""

    def __init__(self, context_ids, config, raw_tokens, eos):
        size = config.no_repeat_ngram_size
        self.grams = None
        if config.passage_ngrams and size:
            self.grams = Counter(tuple(context_ids[i : i + size]) for i in range(len(context_ids) - size + 1))
        self.run, self.numbers = config.passage_number_context, {}
        if self.run:
            self.digit = torch.tensor([any(48 <= byte <= 57 for byte in raw) for raw in raw_tokens])
            self.numbers = {
                run: [token for token in tokens if self.digit[token]]
                for run, tokens in self.following(context_ids, self.run).items()
                if any(self.digit[token] for token in tokens)
            }
        self.follow, self.next, self.places = config.passage_follow, {}, None
        if self.follow:
            self.next = self.following(context_ids, FOLLOW_CONTEXT)
            if config.passage_follow_place:
                self.ids, self.places = list(context_ids), {}
                for position in range(FOLLOW_CONTEXT, len(self.ids)):
                    self.places.setdefault(tuple(self.ids[position - FOLLOW_CONTEXT : position]), []).append(position)
            self.ends = [
                raw.decode("utf-8", "ignore").rstrip("\"')”’ \n").endswith(_SENTENCE_END) or raw.startswith(b"\n")
                for raw in raw_tokens
            ]
            self.ends[eos] = True

    @staticmethod
    def following(ids, length):
        """The tokens that come after each run of ``length`` tokens."""
        after = {}
        for i in range(len(ids) - length):
            after.setdefault(tuple(ids[i : i + length]), set()).add(ids[i + length])
        return {run: sorted(tokens) for run, tokens in after.items()}

    def scores(self, logits, sequence, started):
        """``logits`` after the penalty and the ban. ``sequence`` is the prompt
        and the new tokens; ``started`` says whether there is a new token yet."""
        if self.run and len(sequence) >= self.run:
            allowed = self.numbers.get(tuple(sequence[-self.run :]))
            if allowed:
                other = self.digit.clone().to(logits.device)
                other[allowed] = False
                logits[other] = -torch.inf
        if self.follow and len(sequence) >= FOLLOW_CONTEXT:
            tokens = self.next.get(tuple(sequence[-FOLLOW_CONTEXT:]))
            if tokens and not (started and self.ends[int(logits.argmax())]):
                logits[self.copied(sequence) if self.places is not None else tokens] += self.follow
        return logits

    def copied(self, sequence):
        """The tokens that follow the place the text is copying from: of the places where the passage holds
        the last FOLLOW_CONTEXT tokens, those where it matches ``sequence`` backwards over the longest stretch."""
        best, tokens = 0, set()
        for position in self.places[tuple(sequence[-FOLLOW_CONTEXT:])]:
            length = FOLLOW_CONTEXT
            while (
                length < len(sequence)
                and position - length - 1 >= 0
                and self.ids[position - length - 1] == sequence[-length - 1]
            ):
                length += 1
            if length > best:
                best, tokens = length, {self.ids[position]}
            elif length == best:
                tokens.add(self.ids[position])
        return sorted(tokens)


def repetition_logits(logits, sequence, config, penalized=None, allowed=None, start=0):
    """Apply the repetition penalty to ``penalized`` (default: ``sequence``)
    and the no-repeat n-gram ban to ``sequence``. ``allowed`` maps n-grams
    (tuples of token ids) to how often the ban lets each one end at position
    ``start`` of ``sequence`` or later; what stands before does not count."""
    values = logits.clone()
    penalized = sequence if penalized is None else penalized
    if config.repetition_penalty != 1.0 and penalized:
        indices = torch.tensor(sorted(set(penalized)), device=values.device, dtype=torch.long)
        selected = values[indices]
        values[indices] = torch.where(
            selected < 0, selected * config.repetition_penalty, selected / config.repetition_penalty
        )
    size = config.no_repeat_ngram_size
    if size and len(sequence) >= size - 1:
        prefix = tuple(sequence[-(size - 1) :]) if size > 1 else ()
        banned = {
            sequence[i + size - 1]
            for i in range(len(sequence) - size + 1)
            if tuple(sequence[i : i + size - 1]) == prefix
        }
        if allowed:
            first = max(0, start - size + 1)
            written = Counter(tuple(sequence[i : i + size]) for i in range(first, len(sequence) - size + 1))
            banned = {token for token in banned if written[(*prefix, token)] >= allowed.get((*prefix, token), 0)}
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
def generate(model, tokenizer, prompt, config, *, special_ids, device="cpu", cancel_event=None, context=None):
    """Continue ``prompt``.

    ``context``, if given, is text the model reads before the prompt, e.g. a
    source passage ending in a paragraph break. It is not part of the returned
    text, and the repetition penalty and n-gram ban see only the prompt and
    the new tokens, so the continuation may repeat words of the context.
    With ``config.passage_ngrams`` the ban lets the new tokens write an n-gram
    as often as the context has it, whatever the prompt holds;
    ``config.passage_number_context`` and ``config.passage_follow`` keep a copy
    of the context to its numbers and words (see ``PassageCopy``).
    ``config.passage_contrast`` and ``config.passage_numbers`` apply only with
    a context; the comparison run for the contrast reads the prompt and the new
    tokens without it.

    With ``config.stop_at_sentence_end`` the new text does not end before it
    holds a letter or a digit: until then the end token, a token that opens
    with a line break and a token of sentence-end marks alone are not allowed,
    so the prompt does not come back with nothing or a lone full stop after it.
    """
    device = torch.device(device)
    bos, eos, pad = (special_ids[key] for key in ("<bos>", "<eos>", "<pad>"))
    context_ids = []
    if context is not None:
        if not isinstance(context, str) or not context.strip():
            raise ValueError("context must be non-empty text")
        if config.subject_contrast:
            raise ValueError("Subject contrast does not take a context passage")
        context_ids = tokenizer.encode(context, add_special_tokens=False).ids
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
            space_tokens = torch.tensor(
                [raw.startswith(b" ") for raw in byte_level_tokens(tokenizer)], dtype=torch.bool, device=device
            )
            space_tokens[eos] = True
    if not set(original_ids + prompt_ids + context_ids).isdisjoint((bos, eos, pad)):
        raise ValueError("Prompt must encode control-token spellings as ordinary text")
    raw_tokens = byte_level_tokens(tokenizer) if config.stop_at_sentence_end else None
    model_context = getattr(getattr(model, "config", None), "context_length", config.context_length)
    if config.context_length > model_context:
        raise ValueError("Generation context exceeds model context")
    generator = torch.Generator(device=device).manual_seed(config.seed)
    utf8 = UTF8Constraint(tokenizer) if config.valid_utf8 else None
    null_ids = contrast_ids(tokenizer, model_prompt, config, (bos, eos, pad))
    with_passage = bool(context_ids) and config.passage_contrast > 0
    numbers = None
    if context_ids and (config.passage_numbers or config.passage_number_words):
        numbers = NumberConstraint(tokenizer, context + model_prompt, same_word=config.passage_number_words)
    written = "".join(numbers.texts[t] for t in prompt_ids) if numbers is not None else ""
    claims = ClaimConstraint(tokenizer, context) if context_ids and config.passage_claims else None
    number_bans = claim_bans = 0
    copy = None
    if context_ids and (config.passage_ngrams or config.passage_number_context or config.passage_follow):
        copy = PassageCopy(
            context_ids, config, raw_tokens if raw_tokens is not None else byte_level_tokens(tokenizer), eos
        )
    sequence, generated, stop = [bos, *context_ids, *prompt_ids], [], "max_new_tokens"
    filtered_from = 1 + len(context_ids)  # repetition filters skip <bos> and the context
    no_end, worded = None, False
    if raw_tokens is not None:
        texts = [raw.decode("utf-8", "ignore") for raw in raw_tokens]
        no_end = torch.tensor(
            [
                text.startswith("\n")
                or (not any(char.isalnum() for char in text) and any(char in ".!?…" for char in text))
                for text in texts
            ],
            dtype=torch.bool,
            device=device,
        )
        no_end[eos] = True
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
                x = torch.tensor([sequence[-config.context_length :]], dtype=torch.long, device=device)
                logits = model(x)[0, -1].float()
            else:
                if cache.length == 0 or len(sequence) > config.context_length:
                    cache.reset()
                    inputs = sequence[-config.context_length :]
                else:
                    inputs = sequence[cache.length :]
                x = torch.tensor([inputs], dtype=torch.long, device=device)
                logits = cache.forward(x)[0].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite generation logits")
            if null_ids is not None and position < config.subject_contrast_tokens:
                # The null prompt is short and used for a few tokens only, so it needs no cache.
                null = torch.tensor(
                    [[bos, *null_ids, *generated][-config.context_length :]], dtype=torch.long, device=device
                )
                null_logits = model(null)[0, -1].float()
                if not torch.isfinite(null_logits).all():
                    raise ValueError("Non-finite generation logits")
                logits = subject_contrast_scores(
                    logits, null_logits, config.subject_contrast, config.subject_contrast_floor
                )
            if with_passage:
                # Without the passage the sequence is short, so this run needs no cache either.
                plain = torch.tensor(
                    [[bos, *prompt_ids, *generated][-config.context_length :]], dtype=torch.long, device=device
                )
                plain_logits = model(plain)[0, -1].float()
                if not torch.isfinite(plain_logits).all():
                    raise ValueError("Non-finite generation logits")
                logits = subject_contrast_scores(
                    logits, plain_logits, config.passage_contrast, config.passage_contrast_floor
                )
            if numbers is not None:
                banned = numbers.banned(written)
                if banned:
                    index = torch.tensor(sorted(banned), dtype=torch.long, device=device)
                    number_bans += int(logits.argmax()) in banned
                    # Far below every other score but finite: kept in order as a last resort.
                    logits = logits.clone()
                    logits[index] -= 1e5
            if claims is not None:
                banned = claims.banned(tokenizer.decode(prompt_ids + generated))
                if banned:
                    claim_bans += int(logits.argmax()) in banned
                    logits = logits.clone()
                    logits[torch.tensor(sorted(banned), dtype=torch.long, device=device)] -= 1e5
            logits = repetition_logits(
                logits,
                sequence[filtered_from:],
                config,
                generated if config.repetition_scope == "generated" else None,
                copy.grams if copy else None,
                len(prompt_ids),
            )
            if copy:
                logits = copy.scores(logits, sequence[filtered_from:], bool(generated))
            logits[bos] = logits[pad] = -torch.inf
            if no_end is not None and not worded:
                logits = logits.masked_fill(no_end, -torch.inf)
            if position == 0 and space_tokens is not None:
                # Byte BPE normally merges a separator with the following
                # word. Condition the first new token on that separator,
                # instead of feeding a detached space token to the model.
                logits.masked_fill_(~space_tokens, -torch.inf)
            if utf8 is not None:
                allowed = torch.tensor(
                    utf8.allowed(remaining_tokens=config.max_new_tokens - position), dtype=torch.bool, device=device
                )
                logits.masked_fill_(~allowed, -torch.inf)
                if not utf8.complete:
                    logits[eos] = -torch.inf
            values = filter_logits(logits, config)
            token = (
                int(values.argmax())
                if config.greedy
                else int(torch.multinomial(torch.softmax(values, dim=-1), 1, generator=generator))
            )
            if token == eos:
                stop = "eos"
                break
            if raw_tokens is not None and generated and worded and (utf8 is None or utf8.complete):
                head = raw_tokens[token]
                # Closing quotes and brackets may be separate tokens after "!".
                last = b"".join(raw_tokens[t] for t in generated[-4:]).decode("utf-8", "ignore").rstrip("\"')”’")
                if head.startswith(b"\n") or (head.startswith(b" ") and last.endswith((".", "!", "?", "…"))):
                    stop = "sentence_end"
                    break
            generated.append(token)
            sequence.append(token)
            if no_end is not None and not worded:
                worded = any(
                    char.isalnum() for char in b"".join(raw_tokens[t] for t in generated).decode("utf-8", "ignore")
                )
            if numbers is not None:
                written += numbers.texts[token]
            if utf8 is not None:
                utf8.accept(token)
        normalized_model_prompt = tokenizer.decode(prompt_ids)
        model_text = tokenizer.decode(prompt_ids + generated)
        if not model_text.startswith(normalized_model_prompt):
            raise ValueError("Decoded output did not preserve the normalized prompt")
        continuation = model_text[len(normalized_model_prompt) :]
        normalized_prompt = tokenizer.decode(original_ids)
        boundary = {}
        if healed_spaces:
            if continuation:
                if not continuation.startswith(" "):
                    raise ValueError("Healed generation did not preserve the required word separator")
                continuation = continuation[1:]
            boundary = {
                "prompt_boundary": {
                    "healed_ascii_spaces": healed_spaces,
                    "model_prompt": model_prompt,
                    "normalized_model_prompt": normalized_model_prompt,
                    "decoded_model_text": model_text,
                }
            }
        full_text = normalized_prompt + continuation
        if config.subject_contrast:
            boundary["subject_contrast_prompt"] = None if null_ids is None else tokenizer.decode(null_ids)
        if context is not None:
            boundary.update(context=context, context_tokens=len(context_ids))
            if numbers is not None:
                boundary["number_bans"] = number_bans  # steps where the best token wrote a number not allowed
            if claims is not None:
                boundary["claim_bans"] = claim_bans  # steps where the best token completed a claim not allowed
        return {
            "prompt": prompt,
            "normalized_prompt": normalized_prompt,
            "config": asdict(config),
            "new_token_ids": generated,
            "stop": stop,
            "continuation": continuation,
            "text": full_text,
            **boundary,
        }
    finally:
        model.train(was_training)


# A finished text of n new tokens is ranked by its log-probability over ((BEAM_LENGTH + n + 1) / (BEAM_LENGTH + 1))
# ** BEAM_POWER, so that a longer sentence is not passed over only for being longer.
BEAM_LENGTH, BEAM_POWER = 5, 0.7
_CLOSERS = "\"')”’"


def generate_beam(model, tokenizer, prompt, config, *, special_ids, device="cpu", cancel_event=None):
    """Continue ``prompt`` by beam search of width ``config.beam_width``, without a context passage.

    Every step scores the next token of each kept text as greedy decoding does (repetition penalty and n-gram
    ban on the prompt and the new tokens, whole UTF-8 characters, a first token that starts with a space after
    a prompt ending in one) and keeps the ``beam_width`` best texts by summed log-probability. A text may end
    only after a sentence end, where ``generate`` stops with ``stop_at_sentence_end``: its score then takes the
    probability of all tokens that stop there together (the end token, a line break, a new word). The best
    finished text by length-normalized score is returned with stop "sentence_end"; a finished text without
    a letter or digit (a lone full stop) is passed over when another finished text has one. Without a
    finished text after ``max_new_tokens`` the best open text is returned, with stop "max_new_tokens".
    """
    if config.beam_width < 2:
        raise ValueError("generate_beam needs beam_width >= 2")
    device = torch.device(device)
    bos, eos, pad = (special_ids[key] for key in ("<bos>", "<eos>", "<pad>"))
    original_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    prompt_ids, model_prompt, healed_spaces = original_ids, prompt, 0
    raw_tokens = byte_level_tokens(tokenizer)
    space = torch.tensor([raw.startswith(b" ") for raw in raw_tokens], dtype=torch.bool, device=device)
    line = torch.tensor([raw.startswith(b"\n") for raw in raw_tokens], dtype=torch.bool, device=device)
    end = torch.zeros(len(raw_tokens), dtype=torch.bool, device=device)
    end[eos] = True
    if config.heal_trailing_space and prompt.endswith(" "):
        core = prompt.rstrip(" ")
        if core and not core[-1].isspace():
            healed_spaces, model_prompt = len(prompt) - len(core), core
            prompt_ids = tokenizer.encode(core, add_special_tokens=False).ids
    if not set(original_ids + prompt_ids).isdisjoint((bos, eos, pad)):
        raise ValueError("Prompt must encode control-token spellings as ordinary text")
    model_context = getattr(getattr(model, "config", None), "context_length", config.context_length)
    if config.context_length > model_context:
        raise ValueError("Generation context exceeds model context")
    utf8 = UTF8Constraint(tokenizer) if config.valid_utf8 else None

    def sentence_ended(generated):
        last = b"".join(raw_tokens[t] for t in generated[-4:]).decode("utf-8", "ignore").rstrip(_CLOSERS)
        return bool(generated) and last.endswith((".", "!", "?", "…"))

    def rank(item):
        return item[0] / ((BEAM_LENGTH + len(item[1]) + 1) / (BEAM_LENGTH + 1)) ** BEAM_POWER

    def has_word(item):
        return any(char.isalnum() for char in b"".join(raw_tokens[t] for t in item[1]).decode("utf-8", "ignore"))

    beams, finished, stop = [(0.0, [], b"")], [], "max_new_tokens"  # (score, new tokens, bytes of an open character)
    whole_characters = None  # the UTF-8 mask between characters, the same at every step with tokens to spare
    was_training = model.training
    model.eval()
    try:
        for position in range(config.max_new_tokens):
            if cancel_event is not None and cancel_event.is_set():
                stop = "cancelled"
                break
            rows = torch.tensor(
                [[bos, *prompt_ids, *generated][-config.context_length :] for _, generated, _ in beams],
                dtype=torch.long,
                device=device,
            )
            with torch.no_grad():
                logits = model(rows)[:, -1].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite generation logits")
            grown = []
            for (score, generated, pending), row in zip(beams, logits):
                row = repetition_logits(
                    row, prompt_ids + generated, config, generated if config.repetition_scope == "generated" else None
                )
                row[bos] = row[pad] = -torch.inf
                if position == 0 and healed_spaces:
                    row.masked_fill_(~(space | end), -torch.inf)
                if utf8 is not None:
                    left = config.max_new_tokens - position
                    if pending or left < 5 or whole_characters is None:
                        utf8.decoder.setstate((pending, 0))
                        allowed = torch.tensor(utf8.allowed(remaining_tokens=left), dtype=torch.bool, device=device)
                        if not pending and left >= 5:
                            whole_characters = allowed
                    else:
                        allowed = whole_characters
                    row.masked_fill_(~allowed, -torch.inf)
                logp = torch.log_softmax(row, dim=-1)
                stopping = end.clone()
                if generated:
                    stopping |= line
                closed = not pending and sentence_ended(generated)
                if closed:
                    stopping |= space
                    ending = torch.logsumexp(logp[stopping], dim=0).item()
                    if ending > -1e9:
                        finished.append((score + ending, generated))
                logp = logp.masked_fill(stopping, -torch.inf)
                best = torch.topk(logp, config.beam_width)
                for value, token in zip(best.values, best.indices):
                    if not torch.isfinite(value):
                        continue
                    token = int(token)
                    after = b""
                    if utf8 is not None:
                        utf8.decoder.setstate((pending, 0))
                        utf8.decoder.decode(raw_tokens[token], final=False)
                        after = utf8.decoder.getstate()[0]
                    grown.append((score + value.item(), [*generated, token], after))
            beams = sorted(grown, key=lambda item: -item[0])[: config.beam_width]
            if not beams:
                break
        if finished and stop != "cancelled":
            generated, stop = (
                max([item for item in finished if has_word(item)] or finished, key=rank)[1],
                "sentence_end",
            )
        else:
            whole = [beam for beam in beams if not beam[2]] or beams
            generated = max(whole, key=rank)[1] if whole else (max(finished, key=rank)[1] if finished else [])
        normalized_model_prompt = tokenizer.decode(prompt_ids)
        model_text = tokenizer.decode(prompt_ids + generated)
        if not model_text.startswith(normalized_model_prompt):
            raise ValueError("Decoded output did not preserve the normalized prompt")
        continuation = model_text[len(normalized_model_prompt) :]
        normalized_prompt = tokenizer.decode(original_ids)
        boundary = {}
        if healed_spaces:
            if continuation:
                if not continuation.startswith(" "):
                    raise ValueError("Healed generation did not preserve the required word separator")
                continuation = continuation[1:]
            boundary = {
                "prompt_boundary": {
                    "healed_ascii_spaces": healed_spaces,
                    "model_prompt": model_prompt,
                    "normalized_model_prompt": normalized_model_prompt,
                    "decoded_model_text": model_text,
                }
            }
        return {
            "prompt": prompt,
            "normalized_prompt": normalized_prompt,
            "config": asdict(config),
            "new_token_ids": generated,
            "stop": stop,
            "continuation": continuation,
            "text": normalized_prompt + continuation,
            **boundary,
        }
    finally:
        model.train(was_training)
