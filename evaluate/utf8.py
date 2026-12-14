"""Constrain byte-level BPE sampling to well-formed UTF-8 prefixes."""

import codecs
import json


def byte_level_tokens(tokenizer):
    if not hasattr(tokenizer, "to_str") or json.loads(tokenizer.to_str()).get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError("UTF-8 constrained sampling requires a ByteLevel tokenizer")
    values = list(range(ord("!"), ord("~") + 1)) + list(range(161, 173)) + list(range(174, 256))
    characters = list(values)
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            characters.append(256 + extra)
            extra += 1
    reverse = {chr(character): value for value, character in zip(values, characters)}
    vocab = tokenizer.get_vocab()
    tokens = [b""] * (max(vocab.values()) + 1)
    for token, index in vocab.items():
        try:
            tokens[index] = bytes(reverse[character] for character in token)
        except KeyError:
            tokens[index] = b""  # Reserved IDs are separately masked by generation.
    return tokens


class UTF8Constraint:
    def __init__(self, tokenizer):
        self.tokens = byte_level_tokens(tokenizer)
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self.full_byte_coverage = all(bytes([b]) in self.tokens for b in range(256))
        self._completion_cache = {}

    def _can_finish(self, pending, slots):
        if not pending:
            return True
        if slots == 0:
            return False
        required = (2 if pending[0] < 0xE0 else 3 if pending[0] < 0xF0 else 4) - len(pending)
        if self.full_byte_coverage and slots >= required:
            return True
        key = (pending, slots)
        if key not in self._completion_cache:
            possible = False
            for token in self.tokens:
                if not token:
                    continue
                raw = pending + token
                try:
                    raw.decode('utf-8', errors='strict')
                    possible = True
                except UnicodeDecodeError as error:
                    if error.reason == 'unexpected end of data' and error.end == len(raw):
                        possible = self._can_finish(raw[error.start :], slots - 1)
                if possible:
                    break
            self._completion_cache[key] = possible
        return self._completion_cache[key]

    def allowed(self, *, final=False, remaining_tokens=None):
        """Allow only prefixes that can finish within the remaining token budget.

        The budget includes the token being selected. A final-token-only check
        can dead-end after starting a four-byte character two tokens earlier.
        BPE tokens may contain multiple bytes, so completion uses the vocabulary.
        """
        if remaining_tokens is not None and (type(remaining_tokens) is not int or remaining_tokens < 1):
            raise ValueError('remaining_tokens must be a positive integer')
        if final:
            remaining_tokens = 1
        pending = self.decoder.getstate()[0]
        allowed = []
        for token in self.tokens:
            raw = pending + token
            try:
                raw.decode("utf-8", errors="strict")
                allowed.append(True)
            except UnicodeDecodeError as error:
                valid_prefix = error.reason == "unexpected end of data" and error.end == len(raw)
                allowed.append(
                    valid_prefix
                    and (remaining_tokens is None or self._can_finish(raw[error.start :], remaining_tokens - 1))
                )
        return allowed

    @property
    def complete(self):
        return not self.decoder.getstate()[0]

    def accept(self, token):
        self.decoder.decode(self.tokens[token], final=False)
