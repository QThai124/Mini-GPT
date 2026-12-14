"""Verify every persisted decoding case against its prewritten design and file hashes."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tarfile
from evaluate.generation import GenerationConfig
from scripts.analysis.course_decoding_study import metrics


def generation_config_matches(recorded, expected):
    """Accept opt-in fields that postdate the frozen study.

    Missing healing, sentence stopping, subject contrast, passage decoding
    or beam search means disabled and a missing repetition scope means the
    original whole-sequence penalty, as in the original generation path.
    All other fields and explicit values must still match the design.
    """
    recorded = dict(recorded)
    recorded.setdefault('heal_trailing_space', False)
    recorded.setdefault('repetition_scope', 'sequence')
    recorded.setdefault('stop_at_sentence_end', False)
    for name, value in (
        ('subject_contrast', 0.0),
        ('subject_contrast_tokens', 4),
        ('subject_contrast_floor', 0.2),
        ('passage_contrast', 0.0),
        ('passage_contrast_floor', 0.1),
        ('passage_numbers', False),
        ('passage_number_words', False),
        ('passage_claims', False),
        ('passage_ngrams', False),
        ('passage_number_context', 0),
        ('passage_follow', 0.0),
        ('passage_follow_place', False),
        ('beam_width', 0),
    ):
        recorded.setdefault(name, value)
    return (
        type(recorded['heal_trailing_space']) is bool
        and type(recorded['stop_at_sentence_end']) is bool
        and type(recorded['repetition_scope']) is str
        and recorded == expected
    )


def verify(folder):
    folder = Path(folder)
    archived = {}
    archive_path = folder / 'samples.tar.gz'
    if archive_path.exists():
        with tarfile.open(archive_path, 'r:gz') as archive:
            for member in archive:
                if not member.isfile() or member.name in archived or Path(member.name).name != member.name:
                    raise ValueError('Invalid or duplicate archived sample: ' + member.name)
                archived[member.name] = archive.extractfile(member).read()

    def raw(name):
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError('External evidence path: ' + name)
        if path.is_file():
            return path.read_bytes()
        if name in archived:
            return archived[name]
        raise ValueError('Missing evidence file: ' + name)

    read = lambda p: json.loads(raw(p).decode('utf-8-sig'))
    receipt = read('verification.json')
    design = read('design.json')
    results = read('results.json')
    for name, digest in receipt['files'].items():
        if hashlib.sha256(raw(name)).hexdigest() != digest:
            raise ValueError('File checksum differs: ' + name)
    expected = {(m, p, r['id']) for m in design['models'] for p in design['profiles'] for r in design['prompts']}
    expected |= {('bigram', 'categorical', r['id']) for r in design['prompts']}
    actual = [(r['model'], r['profile'], r['prompt_id']) for r in results]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Missing or duplicated decoding case')
    for r in results:
        prompt = next(x for x in design['prompts'] if x['id'] == r['prompt_id'])
        if r['prompt'] != prompt['text'] or r['prompt_group'] != prompt['group']:
            raise ValueError('Prompt identity differs')
        if r != read(f'{r["model"]}-{r["profile"]}-{r["prompt_id"]:02d}.json'):
            raise ValueError('Aggregate and case differ')
        if len(r['new_token_ids']) > design['tokens'] or r['stop'] not in ('eos', 'max_new_tokens'):
            raise ValueError('Incomplete generation')
        if any(r[k] != v for k, v in metrics(r).items()):
            raise ValueError('Diagnostic metric differs')
        if r['model'] == 'bigram':
            if r['seed'] != prompt['seed']:
                raise ValueError('Bigram seed differs')
            continue
        config = GenerationConfig(
            max_new_tokens=design['tokens'],
            context_length=design['context_length'],
            seed=prompt['seed'],
            use_kv_cache=False,
            **design['profiles'][r['profile']],
        )
        if not generation_config_matches(r['config'], asdict(config)):
            raise ValueError('Decoding configuration differs')
        bundle = design['bundles'][r['model']]
        if (
            r['weights_sha256'] != bundle['files']['model.pt']
            or r['tokenizer_sha256'] != bundle['files']['tokenizer.json']
        ):
            raise ValueError('Model provenance differs')
    return {
        'status': 'verified',
        'cases': len(results),
        'complete_neural_groups': len(design['models']) * len(design['profiles']),
        'bigram_cases': len(design['prompts']),
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    print(json.dumps(verify(p.parse_args().folder)))
