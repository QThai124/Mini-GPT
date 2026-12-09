"""Exclude whole TRAIN groups matching verified publisher advertising text."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

from data.news_advertising import AdvertisingMatcher, advertising_blocks
from scripts.analysis.analyze_continuation_learning import read_json, require, sha256


def refine(root, manifest_path, evidence_path, captures, output):
    root, output = root.resolve(), output.resolve()
    require(output.is_relative_to(root) and not output.exists(), 'Use a new output inside the project')
    manifest = read_json(manifest_path)
    evidence = read_json(evidence_path)
    for block in evidence:
        group_dir = (captures / block['group_id']).resolve()
        require(group_dir.is_relative_to(captures.resolve()), 'Invalid evidence group path')
        capture = group_dir / 'capture.html'
        receipt = read_json(group_dir / 'receipt.json')
        require(sha256(capture) == block['capture_sha256'] == receipt['sha256'], 'Capture hash differs')
        require(receipt['url'] == block['url'] and receipt['http_status'] == 200, 'Capture identity differs')
        require(urlparse(block['url']).hostname == 'vnexpress.net', 'Unsupported evidence publisher')
        extracted = advertising_blocks(capture.read_text(encoding='utf-8'), 'vnexpress.net')
        require(extracted[block['index']] == block['text'], 'Evidence is not the observed advertising container')
        require(hashlib.sha256(block['text'].encode()).hexdigest() == block['text_sha256'], 'Evidence text hash differs')
    matcher = AdvertisingMatcher([b['text'] for b in evidence])
    record = manifest['split']['files']['train']
    corpus = root / record['file']
    require(sha256(corpus) == record['sha256'], 'Training hash differs')
    rejected, triggers = set(), []
    total_rows = total_targets = 0
    with corpus.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            require(row.get('split', 'train') == 'train', 'Non-training row')
            total_rows += 1
            total_targets += row['targets_with_eos']
            if row['source'] not in ('tmnam20/Vietnamese-News', 'VLUS06/VietOnlineNews'):
                continue
            match = matcher.match(row['text'])
            if match:
                rejected.add((row['source'], row['group_id']))
                triggers.append(dict(id=row['id'], source=row['source'], group_id=row['group_id'],
                                     text=row['text'], match=match))
    require(total_rows == record['articles'] and total_targets == record['expected_targets_with_eos'], 'Input counts differ')
    require(rejected, 'No observed matching defect; no identical candidate will be created')
    output.mkdir(parents=True)
    path = output / 'train.jsonl'
    removed, kept_rows, kept_targets = [], 0, 0
    removed_targets = Counter()
    with corpus.open('rb') as source, path.open('wb') as dest:
        for line in source:
            row = json.loads(line)
            if (row['source'], row['group_id']) in rejected:
                removed.append(dict(id=row['id'], source=row['source'], group_id=row['group_id'], targets=row['targets_with_eos']))
                removed_targets[row['source']] += row['targets_with_eos']
            else:
                dest.write(line)
                kept_rows += 1
                kept_targets += row['targets_with_eos']
    require(kept_rows + len(removed) == total_rows and kept_targets + sum(removed_targets.values()) == total_targets, 'Subset counts differ')
    candidate = copy.deepcopy(manifest)
    candidate['version'] += '-advertising-v1'
    candidate['split']['files']['train'] = dict(file=path.relative_to(root).as_posix(), sha256=sha256(path),
                                              articles=kept_rows, expected_targets_with_eos=kept_targets)
    candidate['advertising_refinement'] = dict(parent_manifest_sha256=sha256(manifest_path), parent_train_sha256=record['sha256'],
        evidence_sha256=sha256(evidence_path), filter_sha256=sha256(root/'data/news_advertising.py'),
        policy='Whole news source/group exclusion for literal 32-word match to verified box_quangcao; NFC/case/whitespace normalization only.',
        training_only=True, candidate_not_trained=True)
    require(all(candidate['split']['files'][k] == v for k, v in manifest['split']['files'].items() if k != 'train'), 'Heldout changed')
    audit = dict(parent_manifest_sha256=sha256(manifest_path), parent_train_sha256=record['sha256'],
        candidate_train_sha256=sha256(path), total_rows=total_rows, total_targets=total_targets,
        kept_rows=kept_rows, kept_targets=kept_targets, removed_groups=len(rejected), removed_rows=len(removed),
        removed_targets_by_source=dict(removed_targets), trigger_rows=triggers, removed=removed, evidence=evidence,
        exact_line_subset=True, heldout_records_unchanged=True, heldout_text_not_read=True, trained=False,
        limitations=['Only verified literal advertising templates are detected; this is not a general corpus quality certificate.',
                     'Whole-group exclusion also removes legitimate body paragraphs.',
                     'A matching passage may have been reused in prose; triggered passages require review.',
                     'No model-quality improvement has been measured.'])
    for name, payload in [('manifest.json', candidate), ('audit.json', audit)]:
        (output/name).write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--captures', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit = refine(args.root, args.root/args.manifest, args.root/args.evidence, args.root/args.captures, args.root/args.output)
    print(json.dumps({k:v for k,v in audit.items() if k not in ('trigger_rows','removed','evidence')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
