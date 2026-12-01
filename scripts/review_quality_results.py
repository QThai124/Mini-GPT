"""Slice saved generation results and compare identical cases without rerunning models."""
import argparse
from collections import defaultdict
from pathlib import Path

from train.common import file_hash, read_json, write_json


def slices(rows):
    groups = defaultdict(list)
    for row in rows:
        labels = ['task/' + row['kind'], 'source/' + row['kind'] + '/' + row.get('source', 'unknown')]
        if row.get('schema'):
            labels.append('schema/' + row['kind'] + '/' + row['schema'])
        if row.get('query', {}).get('inverse'):
            labels.append('inverse/' + row['kind'])
        query, facts = row.get('query', {}), row.get('facts', {})
        if row['kind'] == 'missing' and query and facts:
            labels.append('missing/' + ('present_entity' if query['entity'] in facts else 'absent_entity'))
        for label in labels:
            groups[label].append(row)
    return {label: dict(
        examples=len(group),
        exact_match=sum(r['scores']['exact_match'] for r in group)/len(group),
        token_f1=sum(r['scores']['token_f1'] for r in group)/len(group),
        abstention_rate=sum(r['abstained'] for r in group)/len(group),
        non_eos=sum(r['stop'] != 'eos' for r in group),
        failure_ids=[r['id'] for r in group if r['scores']['exact_match'] != 1],
    ) for label, group in sorted(groups.items())}


def compare(left, right):
    a, b = ({r['id']: r for r in result['results']} for result in (left, right))
    if len(a) != len(left['results']) or len(b) != len(right['results']):
        raise ValueError('Duplicate evaluation IDs')
    shared = sorted(a.keys() & b.keys())
    for key in shared:
        for field in ('prompt', 'response', 'kind', 'answers'):
            if a[key].get(field) != b[key].get(field):
                raise ValueError(f'Case {key} differs in {field}; not a paired comparison')
    before, after = slices([a[k] for k in shared]), slices([b[k] for k in shared])
    return dict(common_examples=len(shared), left_only=sorted(a.keys()-b.keys()),
        right_only=sorted(b.keys()-a.keys()), common_ids=shared,
        slices={key: dict(before=before[key], after=after[key],
            exact_match_delta=after[key]['exact_match']-before[key]['exact_match'],
            token_f1_delta=after[key]['token_f1']-before[key]['token_f1']) for key in before},
        improved_exact_ids=[k for k in shared if b[k]['scores']['exact_match'] > a[k]['scores']['exact_match']],
        regressed_exact_ids=[k for k in shared if b[k]['scores']['exact_match'] < a[k]['scores']['exact_match']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = read_json(args.result)
    report = dict(result=str(args.result), result_sha256=file_hash(args.result),
        checkpoint_sha256=result['checkpoint_sha256'], slices=slices(result['results']),
        limitations='Lexical diagnostics, not factual accuracy or independent human review. Reading abstention is a false refusal only for answerable cases. Preserve all raw generations.')
    if args.baseline:
        report.update(baseline=str(args.baseline), baseline_sha256=file_hash(args.baseline),
                      paired=compare(read_json(args.baseline), result))
    write_json(args.output, report)


if __name__ == '__main__':
    main()
