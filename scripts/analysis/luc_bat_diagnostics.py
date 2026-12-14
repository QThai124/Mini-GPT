"""Diagnostics for generated lục bát lines, beyond the pass rate.

* Chance level: real 8-syllable lines paired with shuffled 6-syllable lines
  of the same split (20 permutations, seed 0). Rhyme and pass rates of these
  pairs show what well-formed lines reach without using the prompt.
* Tone pattern of the 8-syllable line alone, among lines with 8 syllables,
  overall and per checked position, for real and generated lines.
* Partial copying: share of generated lines with a run of four syllables that
  also occurs in a training line. Exact copies are counted by the scorer.
* Prompt dependence: within one sampling seed, the share of distinct
  8-syllable lines over prompts, the share of samples whose line is also
  produced for another prompt, and the share of passing samples among those.
  A model that ignores the prompt repeats lines and passes only where the
  prompt happens to rhyme with them.
* Stop reasons of the generation.
* Recall of the source: share of generated 8-syllable lines equal to the real
  line of the same stanza after normalization, overall and, with ``--flagged``,
  on the stanzas whose lines also occur in the pretraining corpus.

These are post-hoc diagnostics; the primary score and the gates are unchanged.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from evaluate.luc_bat import EIGHT_RULE, check_couplet, level, normalize_line, syllables

PERMUTATIONS = 20
RUN = 4


def stanzas(path):
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            six, eight = json.loads(line)['text'].split('\n')
            rows.append((six, eight))
    return rows


def chance(pairs, permutations=PERMUTATIONS, seed=0):
    generator = random.Random(seed)
    totals = Counter()
    for _ in range(permutations):
        sixes = [six for six, _ in pairs]
        generator.shuffle(sixes)
        for six, (_, eight) in zip(sixes, pairs):
            result = check_couplet(six, eight)
            totals['rhyme_lenient'] += result['rhyme_lenient']
            totals['passed'] += result['passed']
    count = permutations * len(pairs)
    return {key: totals[key] / count for key in ('rhyme_lenient', 'passed')}


def eight_tones(lines):
    """Tone pattern of 8-syllable lines alone: share fully correct and per position."""
    eights = [syllables(line) for line in lines]
    eights = [words for words in eights if len(words) == 8]
    if not eights:
        return {'lines': 0}
    position = {p: sum(level(w[p - 1]) == wanted for w in eights) / len(eights) for p, wanted in EIGHT_RULE.items()}
    full = sum(all(level(w[p - 1]) == wanted for p, wanted in EIGHT_RULE.items()) for w in eights) / len(eights)
    return {'lines': len(eights), 'pattern_ok': full, 'position_ok': position}


def shared_run_rate(lines, training_lines, size=RUN):
    runs = set()
    for line in training_lines:
        words = syllables(line)
        runs.update(tuple(words[i : i + size]) for i in range(len(words) - size + 1))

    def shares(line):
        words = syllables(line)
        return any(tuple(words[i : i + size]) in runs for i in range(len(words) - size + 1))

    return sum(shares(line) for line in lines) / len(lines)


def prompt_dependence(rows):
    """Repetition of generated lines across prompts within each sampling seed."""
    lines = [normalize_line(row['generated_eight']) for row in rows]
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row['sample_seed'], []).append(index)
    distinct, repeated = [], set()
    for indices in groups.values():
        counts = Counter(lines[i] for i in indices)
        distinct.append(len(counts) / len(indices))
        repeated.update(i for i in indices if counts[lines[i]] > 1)
    passing = [i for i, row in enumerate(rows) if row['primary']]
    return {
        'distinct_share': sum(distinct) / len(distinct),
        'repeated_share': len(repeated) / len(rows),
        'primary_samples': len(passing),
        'primary_from_repeated': sum(i in repeated for i in passing) / len(passing) if passing else None,
    }


def real_line_recall(rows, flagged=()):
    """Share of samples whose 8-syllable line is the real one, overall and on flagged stanzas."""
    same = [normalize_line(row['generated_eight']) == normalize_line(row['real_eight']) for row in rows]
    result = {'samples': len(rows), 'equal_to_real': sum(same) / len(rows)}
    if flagged:
        chosen = [s for s, row in zip(same, rows) if row['id'] in flagged]
        result.update(flagged_samples=len(chosen), flagged_equal_to_real=sum(chosen) / len(chosen) if chosen else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--split', type=Path, required=True, help='Stanza JSONL used for the chance level')
    parser.add_argument('--train', type=Path, required=True, help='Training stanza JSONL')
    parser.add_argument('results', type=Path, nargs='+', help='Outputs of scripts.analysis.luc_bat_generate')
    parser.add_argument(
        '--flagged',
        type=Path,
        help='JSON list of stanza ids (or an object with flagged_test_stanzas) seen in pretraining',
    )
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    flagged = set()
    if args.flagged:
        listed = json.loads(args.flagged.read_text(encoding='utf-8'))
        flagged = set(listed['flagged_test_stanzas'] if isinstance(listed, dict) else listed)
    if args.output.exists():
        raise SystemExit(f'{args.output} exists; choose a new output path')
    pairs = stanzas(args.split)
    training_lines = [line for pair in stanzas(args.train) for line in pair]
    report = {
        'split': args.split.as_posix(),
        'chance_shuffled_sixes': chance(pairs),
        'real_eight_tones': eight_tones([eight for _, eight in pairs]),
        'runs': {},
    }
    for path in args.results:
        rows = json.loads(path.read_text(encoding='utf-8'))['rows']
        lines = [row['generated_eight'] for row in rows]
        report['runs'][path.as_posix()] = {
            'samples': len(rows),
            'stop': dict(Counter(row['stop'] for row in rows)),
            'eight_tones': eight_tones(lines),
            f'shares_{RUN}_syllable_run_with_train': shared_run_rate(lines, training_lines),
            'prompt_dependence': prompt_dependence(rows),
            'real_line_recall': real_line_recall(rows, flagged),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
