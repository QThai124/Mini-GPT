"""Balanced, fixed decoding diagnostics using existing weights; no model selection."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from evaluate.generation import GenerationConfig
from inference.engine import InferenceEngine
from data.ngram_baseline import NGram
from data.vi_tokenizer import load_text_tokenizer

PROMPTS = [
    ('encyclopedic', 'Hà Nội là'),
    ('encyclopedic', 'Việt Nam có'),
    ('encyclopedic', 'Hệ Mặt Trời gồm'),
    ('explanation', 'Trí tuệ nhân tạo là'),
    ('explanation', 'Một chương trình máy tính'),
    ('explanation', 'Quá trình quang hợp'),
    ('procedure', 'Để chuẩn bị một bài thuyết trình,'),
    ('procedure', 'Khi làm việc theo nhóm,'),
    ('procedure', 'Muốn tiết kiệm điện trong gia đình,'),
    ('narrative', 'Buổi sáng hôm ấy,'),
    ('narrative', 'Trong khu vườn nhỏ,'),
    ('narrative', 'Một ngày nọ, người thợ mộc'),
]
PROFILES = {
    'greedy': {'greedy': True},
    'temperature_0.7': {'temperature': 0.7},
    'temperature_1.0': {'temperature': 1.0},
    'temperature_1.3': {'temperature': 1.3},
    'top_k_40': {'temperature': 1.0, 'top_k': 40},
    'top_p_0.9': {'temperature': 1.0, 'top_p': 0.9},
    'demo_combined': {
        'temperature': 1.0,
        'top_k': 40,
        'top_p': 0.9,
        'repetition_penalty': 1.15,
        'no_repeat_ngram_size': 3,
        'valid_utf8': True,
    },
}
MODELS = ('lstm-v2', 'gpt-small-v2', 'gpt-medium-v2', 'gpt-large-v2', 'gpt-quality-v3')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)


def metrics(result):
    ids = result['new_token_ids']
    grams = [tuple(ids[i : i + 3]) for i in range(max(0, len(ids) - 2))]
    return dict(
        new_tokens=len(ids),
        repeated_trigram_fraction=1 - len(set(grams)) / len(grams) if grams else 0,
        replacement_characters=result['continuation'].count('\ufffd'),
        short_under_3_tokens=len(ids) < 3,
    )


def run(root, output, models=MODELS, bigram='outputs/ngram-v2-grouped/bigram.json.gz', context_length=128):
    """Generate every model x profile x prompt sample, the bigram samples and the reading subset.

    The defaults reproduce the 29/11 study of the v2/v3 bundles; the v4 study passes its own
    bundles, bigram and context length.
    """
    root, output, models = Path(root), Path(output), tuple(models)
    if output.exists():
        raise FileExistsError('Choose a new directory; partial or completed evidence is preserved')
    bundles = {
        name: json.loads((root / 'artifacts/models' / name / 'bundle.json').read_text(encoding='utf-8'))
        for name in models
    }
    if len({b['files']['tokenizer.json'] for b in bundles.values()}) != 1:
        raise ValueError('Token-level comparisons require an identical tokenizer')
    design = dict(
        models=models,
        prompts=[dict(id=i, group=g, text=p, seed=4200 + i) for i, (g, p) in enumerate(PROMPTS)],
        profiles=PROFILES,
        tokens=48,
        context_length=context_length,
        device='cpu',
        use_kv_cache=False,
        bundles=bundles,
        qualitative_subset=dict(prompt_ids=[0, 3, 6, 9], neural_profile='temperature_1.0', include_bigram=True),
        rubric=dict(
            grammar='0 largely broken; 1 understandable fragments with errors; 2 mostly grammatical',
            prompt_connection='0 unrelated/contradicts; 1 partial relation; 2 sustained connection',
            coherence='0 broken/repetitive; 1 local coherence; 2 sustained coherent continuation',
            flags=['repetition', 'topic_drift', 'unsupported_assertion', 'broken_grammar', 'truncated'],
        ),
        purpose='Diagnostic continuation study; not independent held-out acceptance, human grading, speed benchmark or hyperparameter selection.',
        limitations=(
            '12 authored prompts, one sampling seed per prompt shared across models/profiles. '
            + ('V3 has different training data/budget. ' if 'gpt-quality-v3' in models else '')
            + 'Demo changes several constraints together; no single-component attribution. Bigram uses its native categorical sampler, a different RNG implementation.'
        ),
        sources={
            p: digest(root / p)
            for p in [
                'scripts/analysis/course_decoding_study.py',
                'evaluate/generation.py',
                'evaluate/utf8.py',
                'inference/engine.py',
                'data/ngram_baseline.py',
                bigram,
            ]
        },
    )
    output.mkdir(parents=True)
    write(output / 'design.json', design)
    results = []
    for model in models:
        engine = InferenceEngine(root / 'artifacts/models' / model, device='cpu', use_kv_cache=False)
        for profile, values in PROFILES.items():
            for row in design['prompts']:
                settings = GenerationConfig(
                    max_new_tokens=48, context_length=context_length, seed=row['seed'], use_kv_cache=False, **values
                )
                result = engine.complete(row['text'], settings)
                result.update(
                    id=f'{model}:{profile}:{row["id"]}',
                    model=model,
                    profile=profile,
                    prompt_id=row['id'],
                    prompt_group=row['group'],
                )
                result.update(metrics(result))
                results.append(result)
                write(output / f'{model}-{profile}-{row["id"]:02d}.json', result)
        print(model, '84 samples complete', flush=True)
        del engine
    folder = root / 'artifacts/models' / models[0]
    tok = load_text_tokenizer(folder / 'tokenizer.json', expected_sha256=bundles[models[0]]['files']['tokenizer.json'])
    ng, provenance = NGram.load(root / bigram)
    if provenance['tokenizer_sha256'] != bundles[models[0]]['files']['tokenizer.json']:
        raise ValueError('Bigram tokenizer mismatch')
    special = json.loads((folder / 'manifest.json').read_text())['tokenizer']['special_token_ids']
    for row in design['prompts']:
        result = ng.generate(tok, row['text'], special_ids=special, seed=row['seed'], max_new_tokens=48)
        result.update(
            id=f'bigram:categorical:{row["id"]}',
            model='bigram',
            profile='categorical',
            prompt_id=row['id'],
            prompt_group=row['group'],
            text=tok.decode(tok.encode(row['text'], add_special_tokens=False).ids + result['new_token_ids']),
            model_sha256=design['sources'][bigram],
            provenance=provenance,
        )
        result.update(metrics(result))
        results.append(result)
        write(output / f'bigram-categorical-{row["id"]:02d}.json', result)
    write(output / 'results.json', results)
    groups = defaultdict(list)
    for r in results:
        groups[(r['model'], r['profile'])].append(r)
    summary = []
    for (model, profile), rows in groups.items():
        if len(rows) != 12 or len({r['prompt_id'] for r in rows}) != 12:
            raise ValueError('Unbalanced coverage')
        summary.append(
            dict(
                model=model,
                profile=profile,
                samples=len(rows),
                repetition_mean=statistics.mean(r['repeated_trigram_fraction'] for r in rows),
                repetition_sd=statistics.stdev(r['repeated_trigram_fraction'] for r in rows),
                mean_new_tokens=statistics.mean(r['new_tokens'] for r in rows),
                replacement_cases=sum(r['replacement_characters'] > 0 for r in rows),
                short_cases=sum(r['short_under_3_tokens'] for r in rows),
                eos_cases=sum(r['stop'] == 'eos' for r in rows),
            )
        )
    write(output / 'summary.json', summary)
    subset = [
        r for r in results if r['prompt_id'] in (0, 3, 6, 9) and r['profile'] in ('temperature_1.0', 'categorical')
    ]
    # Stable anonymous display codes; model mapping is separate from text-reading sheet.
    subset.sort(key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
    reading = []
    mapping = []
    for i, r in enumerate(subset, 1):
        code = f'Q{i:02d}'
        mapping.append(dict(code=code, result_id=r['id']))
        reading.append(
            dict(
                code=code,
                prompt=r['prompt'],
                text=r['text'],
                stop=r['stop'],
                source_sha256=digest(output / f'{r["model"]}-{r["profile"]}-{r["prompt_id"]:02d}.json'),
            )
        )
    write(output / 'reading.json', reading)
    write(output / 'reading-map.json', mapping)
    write(
        output / 'verification.json',
        dict(
            samples=len(results),
            groups=len(summary),
            expected_samples=len(models) * len(PROFILES) * len(PROMPTS) + len(PROMPTS),
            design_sha256=digest(output / 'design.json'),
            results_sha256=digest(output / 'results.json'),
            files={p.name: digest(p) for p in output.glob('*.json')},
            status='completed',
        ),
    )
    print('Completed', len(results), 'samples; qualitative subset', len(subset), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument(
        '--models',
        nargs='+',
        default=list(MODELS),
        help='bundle names under artifacts/models; the first gives the tokenizer',
    )
    p.add_argument(
        '--bigram', default='outputs/ngram-v2-grouped/bigram.json.gz', help='bigram model, relative to --root'
    )
    p.add_argument('--context-length', type=int, default=128)
    a = p.parse_args()
    run(a.root, a.output, a.models, a.bigram, a.context_length)
