"""Prepare the pinned Wikisource Truyen Kieu revision for the optional W2 study.

Split consecutive original couplets BEFORE filtering; never shuffle lines.
Two couplets on either side of each split boundary are held out as a guard.
Keep original wording/punctuation, normalize NFC/spacing, remove line numbers,
deduplicate normalized couplets and prevent shared normalized lines across splits.
No rhyme/tone metric or model output is used to select the corpus.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import unicodedata

from data.vi_tokenizer import load_text_tokenizer
from train.common import file_hash, read_json, write_json


SOURCE_SHA256 = 'f93478bbdf54a39083b053731a6a8df61124d70337c1091c17bd2906ed944d77'
REVISION = 206607
SOURCE_URL = f'https://vi.wikisource.org/w/index.php?oldid={REVISION}'


def words(line):
    return re.findall(r'[^\W\d_]+', unicodedata.normalize('NFC', line).casefold(), flags=re.UNICODE)


def extract_lines(raw):
    import mwparserfromhell

    pages = json.loads(raw)['query']['pages']
    if len(pages) != 1:
        raise ValueError('Expected one source page')
    page = next(iter(pages.values()))
    revision = page['revisions'][0]
    if page['title'] != 'Truyện Kiều' or revision['revid'] != REVISION:
        raise ValueError('Unexpected source title or revision')
    document = mwparserfromhell.parse(revision['slots']['main']['*'])
    poems = [tag for tag in document.filter_tags() if str(tag.tag) == 'poem']
    if len(poems) != 1:
        raise ValueError('Expected exactly one poem element')
    poem = mwparserfromhell.parse(str(poems[0].contents))
    for template in list(poem.filter_templates()):
        if str(template.name).strip().casefold() != 'số':
            raise ValueError('Unexpected template inside poem; review extraction first')
        poem.remove(template)
    lines = [
        unicodedata.normalize('NFC', ' '.join(line.split())) for line in poem.strip_code().splitlines() if line.strip()
    ]
    if len(lines) != 3254:
        raise ValueError(f'Expected 3254 verse lines, received {len(lines)}')
    return lines


def partition(lines, *, guard=2):
    if len(lines) % 2:
        raise ValueError('Source has an unpaired verse line')
    total = len(lines) // 2
    boundaries = (total * 8 // 10, total * 9 // 10)
    splits = {name: [] for name in ('train', 'val', 'test')}
    rejected, seen_pairs, line_splits = [], set(), {}
    for index in range(total):
        pair = lines[2 * index : 2 * index + 2]
        start = 2 * index + 1
        split = 'train' if index < boundaries[0] else 'val' if index < boundaries[1] else 'test'
        normalized = [' '.join(words(line)) for line in pair]
        reason = None
        if any(boundary - guard <= index < boundary + guard for boundary in boundaries):
            reason = 'boundary_guard'
        elif [len(words(line)) for line in pair] != [6, 8]:
            reason = 'not_6_8'
        elif tuple(normalized) in seen_pairs:
            reason = 'duplicate_couplet'
        elif any(line in line_splits and line_splits[line] != split for line in normalized):
            reason = 'line_overlap_with_earlier_split'
        if reason:
            rejected.append({'line_start': start, 'split': split, 'reason': reason})
            continue
        seen_pairs.add(tuple(normalized))
        for line in normalized:
            line_splits[line] = split
        splits[split].append(
            {
                'id': f'kieu-{start:04d}-{start + 1:04d}',
                'work': 'Truyện Kiều',
                'author': 'Nguyễn Du',
                'url': SOURCE_URL,
                'source_lines': [start, start + 1],
                'text': '\n'.join(pair),
            }
        )
    if not all(splits.values()):
        raise ValueError('Each split needs at least one retained couplet')
    return splits, rejected, boundaries


def prepare(root, source, output):
    root = Path(root).resolve()
    source, output = root / source, root / output
    if output.exists() or not output.resolve().is_relative_to(root):
        raise ValueError('Choose a new output directory inside the project')
    if file_hash(source) != SOURCE_SHA256:
        raise ValueError('Source bytes differ from the pinned revision response')
    lines = extract_lines(source.read_bytes())
    splits, rejected, boundaries = partition(lines)
    base = read_json(root / 'outputs/v2-grouped/manifest.json')
    config = dict(base['tokenizer'])
    tokenizer = load_text_tokenizer(root / config['file'], expected_sha256=config['sha256'])
    output.mkdir(parents=True)
    shutil.copyfile(root / config['file'], output / 'tokenizer.json')
    config['file'] = (output / 'tokenizer.json').relative_to(root).as_posix()
    records = {}
    for name, rows in splits.items():
        path = output / f'{name}.jsonl'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        content_tokens = sum(len(tokenizer.encode(row['text'], add_special_tokens=False).ids) for row in rows)
        records[name] = {
            'file': path.relative_to(root).as_posix(),
            'sha256': file_hash(path),
            'articles': len(rows),
            'stanzas': len(rows),
            'verse_lines': 2 * len(rows),
            'content_tokens': content_tokens,
            'expected_targets_with_eos': content_tokens + len(rows),
        }
    overlaps = {}
    line_sets = {
        name: {' '.join(words(line)) for row in rows for line in row['text'].splitlines()}
        for name, rows in splits.items()
    }
    for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        overlaps[f'{left}/{right}'] = len(line_sets[left] & line_sets[right])
    if any(overlaps.values()):
        raise AssertionError('Cross-split normalized line leakage')
    provenance = {
        'title': 'Truyện Kiều',
        'author': 'Nguyễn Du',
        'url': SOURCE_URL,
        'revision': REVISION,
        'retrieved_local_date': '2026-12-02',
        'retrieved_timezone': 'Asia/Saigon',
        'raw_file': source.relative_to(root).as_posix(),
        'raw_sha256': SOURCE_SHA256,
        'work_status': 'Source page marks the original work PD-old (public domain).',
        'transcription_attribution': 'Nguyễn Du; contributors to Vietnamese Wikisource, revision 206607.',
        'transcription_license': 'CC BY-SA 4.0 as linked in the source page footer',
        'license_url': 'https://creativecommons.org/licenses/by-sa/4.0/',
        'changes': 'Extract poem only; remove numbering templates; NFC; normalize within-line whitespace; split consecutive couplets; deduplicate and exclude boundary guards.',
    }
    manifest = {
        'version': 'luc-bat-kieu-20261202-v1',
        'source': provenance,
        'tokenizer': config,
        'batch_contract': {'context_length': 128, 'target_ignore_index': -100, 'padding_side': 'right'},
        'split': {
            'rule': 'First 80%, next 10%, final 10% of original consecutive couplets before filtering; no line shuffle',
            'boundary_couplet_indices_zero_based': boundaries,
            'guard_couplets_per_side': 2,
            'files': records,
            'normalized_line_overlap': overlaps,
        },
        'encoding': 'BOS + existing byte-level BPE(text) + EOS per two-line stanza; EOS inserted by NextTokenDataset, not literal text',
        'experiment_ready': False,
        'pending': [
            'C validates and freezes rhyme/tone metrics, decoder, training seeds and equal target budget',
            'Receive exact LSTM-v2 and GPT-L-v2 checkpoints',
            'Audit possible source overlap in the original v2 pretraining corpus',
        ],
        'limitations': [
            'One work only; contiguous split estimates continuation within this work, not generalization to other authors.',
            'No rhyme/tone filtering or claim that automatic poetic-form metrics have passed.',
            'Test is prepared but not scored or used to select any model.',
        ],
    }
    write_json(output / 'manifest.json', manifest)
    write_json(
        output / 'data-audit.json',
        {
            'original_lines': len(lines),
            'original_couplets': len(lines) // 2,
            'rejected': rejected,
            'retained': {k: len(v) for k, v in splits.items()},
            'normalized_line_overlap': overlaps,
            'builder_sha256': file_hash(Path(__file__)),
        },
    )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--source', type=Path, default=Path('datasets/luc-bat-20261202/source/truyen-kieu-revision.json'))
    p.add_argument('--output', type=Path, default=Path('datasets/luc-bat-20261202/prepared'))
    args = p.parse_args()
    print(json.dumps(prepare(args.root, args.source, args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
