"""Rule-based checks for Vietnamese lục bát couplets (a 6-syllable line then
an 8-syllable line).

A couplet passes when all three hold:

* length: 6 syllables, then 8 syllables;
* tones: syllables 2, 4, 6 of the first line are bằng, trắc, bằng, and
  syllables 2, 4, 6, 8 of the second line are bằng, trắc, bằng, bằng. Bằng is
  the level or falling (huyền) tone; sắc, hỏi, ngã and nặng are trắc. Odd
  positions are free, as in common practice;
* rhyme: syllable 6 of the first line rhymes with syllable 6 of the second.

Rhyme compares the part after the initial consonant, without tone. ``strict``
needs identical letters. ``lenient`` accepts the near rhymes (vần thông) that
traditional verse uses, such as ``dâu``/``đau``, ``đênh``/``sinh``,
``đường``/``vàng`` or ``vui``/``thòi``: after dropping an on-glide o/u, the
codas must be of the same kind (none, i/y, o/u, m, n, ng/nh, p, t, c/ch) and
the first nucleus vowels must be in the same group (central a/ă/â/ơ/ư, front
e/ê/i/y, back o/ô/u). The pass rule uses ``lenient``; both are reported. The
groups follow the usual description of near rhymes and were checked on the
validation split only; the test split is not used to adjust them.

These are form checks only. They say nothing about meaning or whether a line
was copied from training text; ``copied`` reports exact copies separately.
"""

import argparse
import json
from pathlib import Path
import re
import unicodedata

TONE_MARKS = {'̀': 'huyền', '́': 'sắc', '̃': 'ngã', '̉': 'hỏi', '̣': 'nặng'}
LEVEL = {None, 'huyền'}
ONSETS = (
    'ngh',
    'ng',
    'gh',
    'gi',
    'kh',
    'nh',
    'ph',
    'th',
    'tr',
    'ch',
    'qu',
    'b',
    'c',
    'd',
    'đ',
    'g',
    'h',
    'k',
    'l',
    'm',
    'n',
    'p',
    'r',
    's',
    't',
    'v',
    'x',
)
VOWELS = set('aăâeêioôơuưy')
SIX_RULE = {2: 'B', 4: 'T', 6: 'B'}
EIGHT_RULE = {2: 'B', 4: 'T', 6: 'B', 8: 'B'}


def syllables(line):
    """Syllables of a line: runs of letters or digits, lower-cased, NFC."""
    return re.findall(r'[^\W_]+', unicodedata.normalize('NFC', line).casefold())


def tone(syllable):
    """Name of the tone mark, None for the level tone, or 'invalid' when the
    syllable carries more than one tone mark (not valid orthography)."""
    marks = [TONE_MARKS[c] for c in unicodedata.normalize('NFD', syllable) if c in TONE_MARKS]
    if len(marks) > 1:
        return 'invalid'
    return marks[0] if marks else None


def level(syllable):
    """'B' (bằng), 'T' (trắc) or 'X' for a malformed syllable, which satisfies
    neither tone class."""
    value = tone(syllable)
    return 'X' if value == 'invalid' else 'B' if value in LEVEL else 'T'


def toneless(syllable):
    text = ''.join(c for c in unicodedata.normalize('NFD', syllable.casefold()) if c not in TONE_MARKS)
    return unicodedata.normalize('NFC', text)


def rime(syllable):
    """Syllable without its initial consonant and tone."""
    text = toneless(syllable)
    for onset in ONSETS:
        if text.startswith(onset):
            rest = text[len(onset) :]
            if onset == 'gi' and (not rest or rest[0] not in VOWELS):
                return 'i' + rest  # gì, gìn: the i is the vowel
            if rest and rest[0] in VOWELS:
                return rest
    return text


def split_rime(syllable):
    """(nucleus, coda) of the rime, with any on-glide removed."""
    value = rime(syllable)
    if len(value) > 1 and ((value[0] == 'o' and value[1] in 'aăe') or (value[0] == 'u' and value[1] in 'âêyơ')):
        value = value[1:]
    for coda in ('ng', 'nh', 'ch', 'm', 'n', 'p', 't', 'c'):
        if value.endswith(coda) and len(value) > len(coda):
            return value[: -len(coda)], coda
    if len(value) > 1 and value[-1] in 'iyou' and value[-2] in VOWELS:
        # A final i/y or o/u after another vowel is a semivowel coda (ai, ôi,
        # ao, êu), except inside the nuclei uô/iê/ươ, which always take a coda.
        return value[:-1], value[-1]
    return value, ''


CODA_CLASS = {
    '': '',
    'i': 'i',
    'y': 'i',
    'o': 'u',
    'u': 'u',
    'm': 'm',
    'n': 'n',
    'ng': 'ng',
    'nh': 'ng',
    'p': 'p',
    't': 't',
    'c': 'c',
    'ch': 'c',
}
NUCLEUS_GROUP = {**dict.fromkeys('aăâơư', 'central'), **dict.fromkeys('eêiy', 'front'), **dict.fromkeys('oôu', 'back')}


def close_rime(syllable):
    """Rhyme class used for near rhymes (vần thông): coda class plus the group
    of the first nucleus vowel (central a/ă/â/ơ/ư, front e/ê/i, back o/ô/u)."""
    nucleus, coda = split_rime(syllable)
    return NUCLEUS_GROUP.get(nucleus[:1], nucleus[:1]), CODA_CLASS[coda]


def pattern_ok(words, rule):
    return all(level(words[position - 1]) == wanted for position, wanted in rule.items())


def check_couplet(six, eight):
    first, second = syllables(six), syllables(eight)
    length = len(first) == 6 and len(second) == 8
    result = {
        'six_syllables': len(first),
        'eight_syllables': len(second),
        'length_ok': length,
        'tones_ok': False,
        'rhyme_strict': False,
        'rhyme_lenient': False,
        'malformed': [w for w in first + second if tone(w) == 'invalid'],
    }
    if length:
        result['tones_ok'] = pattern_ok(first, SIX_RULE) and pattern_ok(second, EIGHT_RULE)
        result['rhyme_strict'] = rime(first[5]) == rime(second[5])
        result['rhyme_lenient'] = close_rime(first[5]) == close_rime(second[5])
    result['passed'] = result['length_ok'] and result['tones_ok'] and result['rhyme_lenient']
    return result


def normalize_line(line):
    return ' '.join(syllables(line))


def eight_from_continuation(continuation):
    """The line a model writes after a 6-syllable prompt: the first non-empty
    line of its continuation."""
    for line in continuation.split('\n'):
        if line.strip():
            return line.strip()
    return ''


def summarise(pairs, training_lines=(), ids=None):
    known = {normalize_line(line) for line in training_lines}
    rows = []
    for index, (six, eight) in enumerate(pairs):
        row = check_couplet(six, eight)
        row['copied'] = bool(known) and normalize_line(eight) in known
        if ids is not None:
            row = {'id': ids[index], 'six': six, 'eight': eight, **row}
        rows.append(row)
    total = len(rows)
    rate = lambda key: (sum(r[key] for r in rows) / total) if total else None
    return {
        'pairs': total,
        **{key: rate(key) for key in ('length_ok', 'tones_ok', 'rhyme_strict', 'rhyme_lenient', 'passed', 'copied')},
        'rows': rows,
    }


def read_records(path):
    """Couplets with ids from one of three layouts:

    * JSONL with ``six`` and ``eight``;
    * JSONL stanzas with ``text`` (the 6- and 8-syllable lines separated by a
      line break) and ``id``;
    * a JSON list of saved generation results with ``prompt`` and
      ``continuation``; the 8-syllable line is the first non-empty line.
    """
    text = Path(path).read_text(encoding='utf-8')
    records = []
    if Path(path).suffix == '.jsonl':
        for number, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            if 'text' in row:
                lines = [part.strip() for part in row['text'].splitlines() if part.strip()]
                if len(lines) != 2:
                    raise ValueError(f"{row.get('id', number)}: expected two lines, found {len(lines)}")
                six, eight = lines
            else:
                six, eight = row['six'], row['eight']
            records.append({'id': row.get('id', number), 'six': six, 'eight': eight})
        return records
    for number, row in enumerate(json.loads(text)):
        records.append(
            {'id': row.get('id', number), 'six': row['prompt'], 'eight': eight_from_continuation(row['continuation'])}
        )
    return records


def read_pairs(path):
    return [(r['six'], r['eight']) for r in read_records(path)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        'pairs', type=Path, help='JSONL of {six, eight} or {id, text}, or JSON list of generation results'
    )
    parser.add_argument('--training-lines', type=Path, help='Text file, one training line per row, for copy checks')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    lines = args.training_lines.read_text(encoding='utf-8').splitlines() if args.training_lines else ()
    records = read_records(args.pairs)
    summary = summarise([(r['six'], r['eight']) for r in records], lines, ids=[r['id'] for r in records])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
