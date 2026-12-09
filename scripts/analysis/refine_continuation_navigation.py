"""Create a byte-preserving, whole-group training subset; leave validation fixed."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path

from data.news_navigation import news_navigation_reason
from scripts.analysis.analyze_continuation_learning import read_json, require, sha256


NEWS_SOURCES = frozenset(('VLUS06/VietOnlineNews', 'tmnam20/Vietnamese-News'))


def refine(root, manifest_path, output):
    root, manifest_path, output = root.resolve(), manifest_path.resolve(), output.resolve()
    require(not output.exists(), 'Use a new candidate directory')
    require(output.is_relative_to(root), 'Output must be inside the project')
    manifest = read_json(manifest_path)
    record = manifest['split']['files']['train']
    corpus = root / record['file']
    require(sha256(corpus) == record['sha256'], 'Training corpus hash differs')
    rejected, triggers = set(), []
    total_rows = total_targets = 0
    with corpus.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            require(row.get('split', 'train') == 'train', 'Non-training row')
            total_rows += 1
            total_targets += row['targets_with_eos']
            if row['source'] not in NEWS_SOURCES:
                continue
            reason = news_navigation_reason(row['text'])
            if reason:
                key = (row['source'], row['group_id'])
                rejected.add(key)
                triggers.append(dict(id=row['id'], source=row['source'], group_id=row['group_id'],
                                     text=row['text'], reason=reason))
    require(total_rows == record['articles'] and total_targets == record['expected_targets_with_eos'], 'Input counts differ')
    require(rejected, 'No observed defect found; do not create an identical candidate')
    output.mkdir(parents=True)
    candidate_path = output / 'train.jsonl'
    removed = []
    counts, targets, kept_rows, kept_targets = Counter(), Counter(), 0, 0
    with corpus.open('rb') as stream, candidate_path.open('wb') as dest:
        for line in stream:
            row = json.loads(line)
            if (row['source'], row['group_id']) in rejected:
                removed.append(dict(id=row['id'], source=row['source'], group_id=row['group_id'],
                                    targets=row['targets_with_eos']))
                counts[row['source']] += 1
                targets[row['source']] += row['targets_with_eos']
            else:
                dest.write(line)
                kept_rows += 1
                kept_targets += row['targets_with_eos']
    require(kept_rows + len(removed) == total_rows and kept_targets + sum(targets.values()) == total_targets,
            'Subset accounting differs')
    candidate = copy.deepcopy(manifest)
    candidate['version'] += '-navigation-v1'
    candidate['split']['files']['train'] = dict(file=candidate_path.relative_to(root).as_posix(),
                                              sha256=sha256(candidate_path), articles=kept_rows,
                                              expected_targets_with_eos=kept_targets)
    candidate['navigation_refinement'] = dict(parent_manifest_sha256=sha256(manifest_path),
                                             parent_train_sha256=record['sha256'],
                                             policy='Whole source/group exclusion for explicit news roundup heading with >=3 semicolon-separated items; no text rewrite.',
                                             filter_sha256=sha256(root/'data/news_navigation.py'),
                                             training_only=True, candidate_not_trained=True)
    for key, value in manifest['split']['files'].items():
        if key != 'train':
            require(candidate['split']['files'][key] == value, 'Held-out record changed')
    audit = dict(parent_manifest_sha256=sha256(manifest_path), parent_train_sha256=record['sha256'],
                 candidate_train_sha256=sha256(candidate_path), total_rows=total_rows, total_targets=total_targets,
                 kept_rows=kept_rows, kept_targets=kept_targets, removed_groups=len(rejected),
                 removed_rows_by_source=dict(counts), removed_targets_by_source=dict(targets),
                 trigger_rows=triggers, removed_rows=removed, exact_line_subset=True,
                 validation_and_test_manifest_records_unchanged=True, heldout_text_not_read=True,
                 trained=False, limitations=['Narrow observed rule; does not detect all unrelated links or prove remaining corpus quality.',
                                            'Whole-group exclusion also removes good paragraphs from the affected articles.',
                                            'No evidence yet that removing this small subset improves model outputs.'])
    for filename, payload in [('manifest.json', candidate), ('audit.json', audit)]:
        (output/filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--manifest', type=Path, default=Path('outputs/continuation-news-augmentation-v2/augmented-manifest.json'))
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    audit = refine(a.root, a.root/a.manifest, a.output)
    print(json.dumps({k: v for k, v in audit.items() if k not in ('trigger_rows', 'removed_rows')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
