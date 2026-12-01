"""Read-only conditional scoring; authored diagnostic cases never enter training."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F


@torch.inference_mode()
def continuation_nll(model, prefix, continuation, device='cpu'):
    if not prefix or not continuation:
        raise ValueError('Both prefix and continuation must be nonempty')
    ids = prefix + continuation
    if len(ids) - 1 > model.config.context_length:
        raise ValueError('No cropping is permitted in this diagnostic')
    was_training = model.training
    model.eval()
    try:
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        logits = model(x)[0, len(prefix)-1:].float()
        y = torch.tensor(continuation, dtype=torch.long, device=device)
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite logits')
        losses = F.cross_entropy(logits, y, reduction='none')
        # Independent last-position forwards detect incorrect target alignment.
        for i in {0, len(continuation)-1}:
            direct = model(torch.tensor([ids[:len(prefix)+i]], device=device))[0, -1].float()
            torch.testing.assert_close(logits[i], direct, rtol=3e-5, atol=3e-5)
        values = losses.cpu().tolist()
        return dict(token_nll=values, sum_nll=sum(values), mean_nll=sum(values)/len(values), targets=len(values))
    finally:
        model.train(was_training)


def score_pair(model, prefixes, candidates, device='cpu'):
    """Candidate0 is correct for context0; candidate1 for context1.

    Keep identical candidate IDs across the two contexts, so the cross-context
    change in log odds cancels length and unconditional candidate preference.
    """
    scores = [[continuation_nll(model, p, c, device) for c in candidates] for p in prefixes]
    margins = [r[1]['sum_nll']-r[0]['sum_nll'] for r in scores]
    return dict(scores=scores, candidate0_log_odds=margins,
                correct=[margins[0] > 0, margins[1] < 0],
                both_correct=margins[0] > 0 and margins[1] < 0,
                context_effect=margins[0]-margins[1])


def state_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(root, spec_path, output, device):
    from train.runtime import prepare_cuda_environment, runtime_provenance
    from train.checkpoint import load_checkpoint
    from train.common import create_model, file_hash
    prepare_cuda_environment()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    if spec['training_allowed'] or spec['acceptance_used']:
        raise ValueError('Diagnostic specification scope invalid')
    output.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for arm, rec in spec['checkpoints'].items():
        path = Path(rec['file'])
        if not path.is_absolute():
            path = root / path
        assert file_hash(path) == rec['sha256']
        saved = load_checkpoint(path)
        assert saved['provenance']['tokenizer_sha256'] == spec['tokenizer_sha256']
        model = create_model({**saved['model_config'], 'attention_backend':'manual'}).to(device)
        model.load_state_dict(saved['model'], strict=True)
        model.eval()
        del saved
        before = state_digest(model)
        pairs = []
        for case in spec['pairs']:
            result = score_pair(model, case['prefix_ids'], case['candidate_ids'], device)
            pairs.append(dict(id=case['id'], category=case['category'], **result))
        natural = []
        groups = defaultdict(list)
        for case in spec['natural']:
            groups[(case['split'], case['source'])].append(case)
        for key, cases in groups.items():
            assert len(cases) >= 2
            for i, case in enumerate(cases):
                other = cases[(i+1) % len(cases)]
                assert case['group_id'] != other['group_id']
                own = continuation_nll(model, case['prefix_ids'], case['reference_ids'], device)
                swap = continuation_nll(model, other['prefix_ids'], case['reference_ids'], device)
                no_context = continuation_nll(model, [0], case['reference_ids'], device)
                natural.append(dict(id=case['id'], split=key[0], source=key[1],
                    swapped_id=other['id'], own=own, swapped=swap, no_context=no_context,
                    own_context_gain=swap['mean_nll']-own['mean_nll'],
                    bos_context_gain=no_context['mean_nll']-own['mean_nll']))
        assert state_digest(model) == before, 'Read-only inference mutated model'
        categories = {}
        for category in sorted({p['category'] for p in pairs}):
            rows = [p for p in pairs if p['category'] == category]
            categories[category] = dict(pairs=len(rows), both_correct=sum(p['both_correct'] for p in rows),
                contexts_correct=sum(sum(p['correct']) for p in rows), contexts=2*len(rows),
                positive_context_effect=sum(p['context_effect'] > 0 for p in rows),
                mean_context_effect=sum(p['context_effect'] for p in rows)/len(rows))
        domain = {}
        for key in groups:
            rows = [p for p in natural if (p['split'],p['source']) == key]
            domain['/'.join(key)] = dict(cases=len(rows),
                own_better_than_swapped=sum(p['own_context_gain'] > 0 for p in rows),
                own_context_gain=sum(p['own_context_gain'] for p in rows)/len(rows),
                bos_context_gain=sum(p['bos_context_gain'] for p in rows)/len(rows))
        summary = dict(categories=categories, natural_domains=domain, parameters_unchanged=True)
        result = dict(checkpoint=rec, spec_sha256=file_hash(spec_path), model_state_sha256=before,
            runtime=runtime_provenance(torch.device(device), 'fp32'), summary=summary, pairs=pairs, natural=natural)
        (output / f'{arm}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        summaries[arm] = summary
        del model
        print(arm, json.dumps(summary, ensure_ascii=False), flush=True)
    (output/'summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    run(a.root, a.spec, a.output, a.device)
