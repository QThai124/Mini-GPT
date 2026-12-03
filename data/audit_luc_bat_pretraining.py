"""Check exact normalized verse/couplet exposure in the frozen pretraining corpus.

This is a data-only audit, not evaluation on held-out test. It does not change
any split and cannot rule out paraphrases, spelling variants or unseen corpora.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json

from data.prepare_luc_bat import words
from train.common import file_hash, read_json, write_json


def normalized(text):
    return ' ' + ' '.join(words(text)) + ' '


def phrase_index(poetry):
    import ahocorasick
    index = defaultdict(list)
    for split, rows in poetry.items():
        for row in rows:
            lines = row['text'].splitlines()
            if len(lines) != 2:
                raise ValueError('This audit expects two-line stanzas')
            for number, line in enumerate(lines, 1):
                index[normalized(line)].append({'split': split, 'id': row['id'], 'kind': 'line', 'line': number})
            index[normalized(row['text'])].append({'split': split, 'id': row['id'], 'kind': 'couplet'})
    if not index:
        raise ValueError('No poetry phrases to audit')
    automaton = ahocorasick.Automaton()
    for phrase, locations in index.items():
        automaton.add_word(phrase, (phrase.strip(), locations))
    automaton.make_automaton()
    return automaton


def scan(automaton, rows, reference_split):
    matches = []
    for row in rows:
        seen = set()
        for _, (phrase, locations) in automaton.iter(normalized(row['text'])):
            if phrase in seen:
                continue
            seen.add(phrase)
            matches.append({'reference_split': reference_split, 'article_id': row['id'],
                            'title': row.get('title'), 'url': row.get('url'),
                            'normalized_poetry_phrase': phrase, 'poetry_locations': locations})
    return matches


def verified_rows(root, manifest):
    result, hashes = {}, {}
    for split, record in manifest['split']['files'].items():
        path = root / record['file']
        digest = file_hash(path)
        if digest != record['sha256']:
            raise ValueError(f'Corpus hash mismatch: {path}')
        result[split] = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if len(result[split]) != record['articles']:
            raise ValueError(f'Article count mismatch: {path}')
        hashes[split] = digest
    return result, hashes


def audit(root, poetry_manifest, reference_manifest, output):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError('Use a new output file; preserve previous audits')
    poetry, poetry_hashes = verified_rows(root, read_json(root / poetry_manifest))
    reference, reference_hashes = verified_rows(root, read_json(root / reference_manifest))
    automaton = phrase_index(poetry)
    hits = [hit for split, rows in reference.items() for hit in scan(automaton, rows, split)]
    summary = {}
    for reference_split in reference:
        summary[reference_split] = {}
        for split, rows in poetry.items():
            relevant = [loc for hit in hits if hit['reference_split'] == reference_split
                        for loc in hit['poetry_locations'] if loc['split'] == split]
            lines = {(loc['id'], loc['line']) for loc in relevant if loc['kind'] == 'line'}
            couplets = {loc['id'] for loc in relevant if loc['kind'] == 'couplet'}
            affected = {loc['id'] for loc in relevant}
            summary[reference_split][split] = {'stanzas': len(rows), 'matched_lines': len(lines),
                                              'matched_complete_couplets': len(couplets),
                                              'stanzas_with_any_match': len(affected),
                                              'affected_stanza_ids': sorted(affected)}
    result = {'schema': 'luc-bat-pretraining-overlap-v1',
              'normalization': 'NFC, casefold, alphabetic syllables; punctuation/whitespace ignored; whole-syllable boundaries',
              'poetry_manifest_sha256': file_hash(root / poetry_manifest),
              'reference_manifest_sha256': file_hash(root / reference_manifest),
              'poetry_split_sha256': poetry_hashes, 'reference_split_sha256': reference_hashes,
              'summary': summary, 'matches': hits,
              'limits': 'Exact normalized phrases only, not semantic or spelling-variant matching. No splits changed or model evaluated.',
              'audit_source_sha256': file_hash(Path(__file__))}
    write_json(output, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--poetry-manifest', type=Path, default=Path('datasets/luc-bat-20261202/prepared/manifest.json'))
    p.add_argument('--reference-manifest', type=Path, default=Path('outputs/v2-grouped/manifest.json'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = audit(a.root, a.poetry_manifest, a.reference_manifest, a.output)
    print(json.dumps(result['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
