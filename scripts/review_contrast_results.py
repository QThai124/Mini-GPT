"""Report paired contrast failures without treating lexical overlap as factual truth."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

from train.common import file_hash, read_json, write_json


def normalized(text):
    return re.sub(r'\s+', ' ', text.strip()).casefold().rstrip('.!?')


def answer_text(row, field):
    return row[field].strip() if row['kind'] == 'copy' else normalized(row[field])


def review(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get('source') in ('project_counterfactual_policy', 'project_counterfactual_roles', 'project_counterfactual_symbol_binding') and row.get('mode') != 'missing_price':
            question = row['prompt'].split('\nCâu hỏi:', 1)[1]
            groups[(row['source'], row['group'], row['mode'], question)].append(row)
    totals = defaultdict(lambda: dict(pairs=0, both_exact=0, same_prediction_on_opposite_facts=0, failures=[]))
    for (source, group, mode, question), pair in groups.items():
        if len(pair) != 2:
            raise ValueError(f'Contrast requires exactly two records: {group}/{mode}')
        left, right = pair
        if answer_text(left, 'response') == answer_text(right, 'response'):
            raise ValueError(f'Contrast references must differ: {group}/{mode}')
        if left['prompt'] == right['prompt']:
            raise ValueError(f'Contrast evidence must differ: {group}/{mode}')
        if source == 'project_counterfactual_policy':
            if {left['facts']['allowed'], right['facts']['allowed']} != {True, False}:
                raise ValueError(f'Policy polarity must change: {group}')
        elif source == 'project_counterfactual_roles':
            if left['facts']['giver'] != right['facts']['recipient'] or left['facts']['recipient'] != right['facts']['giver']:
                raise ValueError(f'Roles must reverse: {group}')
        else:
            a, b = left['facts'], right['facts']
            if set(a) != set(b) or len(a) != 2 or set(a.values()) != set(b.values()) or any(a[k] == b[k] for k in a):
                raise ValueError(f'Symbol bindings must swap: {group}')
        label = source + '/' + mode
        record = totals[label]; record['pairs'] += 1
        correct = all(answer_text(r, 'prediction') == answer_text(r, 'response') for r in pair)
        record['both_exact'] += correct
        record['same_prediction_on_opposite_facts'] += answer_text(left, 'prediction') == answer_text(right, 'prediction')
        if not correct:
            record['failures'].append(dict(group=group, ids=[r['id'] for r in pair],
                predictions=[r['prediction'] for r in pair], references=[r['response'] for r in pair]))
    return {key: {**value, 'both_exact_rate': value['both_exact']/value['pairs']} for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    result = read_json(args.result)
    report = review(result['results'])
    if not report: raise ValueError('No contrast records in result')
    write_json(args.output, dict(result=str(args.result), result_sha256=file_hash(args.result),
        checkpoint_sha256=result['checkpoint_sha256'], contrasts=report,
        limitations=['Both-exact accepts only case/whitespace/terminal sentence punctuation differences except copy, which preserves all internal characters; valid paraphrases may fail.',
                     'This synthetic paired probe is not factual accuracy or a general confidence measure.',
                     'All failures are retained; inspect paraphrases and polarity directly.']))


if __name__ == '__main__': main()
