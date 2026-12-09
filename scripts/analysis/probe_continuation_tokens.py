"""Lock natural prefixes, then inspect true-token fit and free-running repetition.

Prepare and run are separate so cases and checkpoint are frozen before inference.
No optimizer, acceptance prompts, test documents, or training changes are used.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import hashlib

import torch
import torch.nn.functional as F

from data.vi_tokenizer import load_text_tokenizer, encode_document
from scripts.analysis.analyze_continuation_learning import read_json, require, sha256
from train.checkpoint import load_checkpoint
from train.common import create_model


REFERENCE_SHA = 'bea73a9703bee3be069950f6655c4d5e7c11725689059e4c009e1afc6b2077d4'
MANIFEST_SHA = '53439a461dd24be2e33b6abb5960a2964cc91143e7caebefc44fff4b72bab2b0'
SOURCE_SPLITS = {
    'train': ['tmnam20/Vietnamese-News', 'VLUS06/VietOnlineNews', 'wikimedia/wikipedia', 'vietgpt/truyencotich_vi'],
    'val': ['VLUS06/VietOnlineNews'],
    'wiki_val': ['wikimedia/wikipedia'],
    'fairy_val': ['vietgpt/truyencotich_vi'],
}


def source_identity(row, split):
    """Legacy wiki_val has article IDs/URLs but no source/group columns."""
    source = row.get('source')
    if source is None:
        require(split == 'wiki_val' and row.get('url', '').startswith('https://vi.wikipedia.org/wiki/'),
                'Missing source outside frozen Wikipedia validation')
        return 'wikimedia/wikipedia', 'wiki-' + str(row['id'])
    group = row.get('group_id')
    require(group is not None, 'Missing group ID')
    return source, group


def repeated_next_tokens(sequence, size=4):
    require(size >= 2, 'Use ngrams of size >= 2')
    suffix = tuple(sequence[-(size-1):])
    return {sequence[i+size-1] for i in range(len(sequence)-size+1)
            if tuple(sequence[i:i+size-1]) == suffix}


def token_statistics(logits, targets):
    """Ranks are optimistic on exact ties (one plus strictly greater logits)."""
    require(logits.ndim == 2 and targets.ndim == 1 and len(logits) == len(targets), 'Shape mismatch')
    require(bool(torch.isfinite(logits).all()), 'Non-finite logits')
    selected = logits.gather(1, targets[:, None]).squeeze(1)
    ranks = (logits > selected[:, None]).sum(-1) + 1
    losses = F.cross_entropy(logits.float(), targets, reduction='none')
    probs = logits.float().softmax(-1)
    entropy = -(probs * logits.float().log_softmax(-1)).sum(-1)
    return dict(nll=losses.cpu().tolist(), rank=ranks.cpu().tolist(),
                target_probability=(-losses).exp().cpu().tolist(), entropy=entropy.cpu().tolist(),
                top1_correct=(logits.argmax(-1) == targets).cpu().tolist(),
                top5_rank=(ranks <= 5).cpu().tolist())


@torch.inference_mode()
def probe_case(model, prefix, reference, *, bos=0, eos=1, pad=2, device='cpu'):
    require(len(prefix) > 0 and len(reference) > 0 and prefix[0] == bos, 'Invalid case')
    require(set(reference).isdisjoint((bos, eos, pad)), 'Reference horizon must contain ordinary tokens')
    require(len(prefix) + len(reference) - 1 <= model.config.context_length, 'Probe would crop context')
    was_training = model.training
    model.eval()
    try:
        all_ids = torch.tensor([prefix + reference], device=device)
        logits = model(all_ids[:, :-1])[0, len(prefix)-1:].float()
        targets = all_ids[0, len(prefix):]
        teacher = token_statistics(logits, targets)
        # Independently check the shift at the first and last scored positions.
        for index in (0, len(reference)-1):
            direct = model(all_ids[:, :len(prefix)+index])[0, -1].float()
            torch.testing.assert_close(logits[index], direct, atol=3e-5, rtol=3e-5)
        teacher['repeat4_probability'] = []
        for i, scores in enumerate(logits):
            repeated = repeated_next_tokens(prefix[1:] + reference[:i])
            teacher['repeat4_probability'].append(float(scores.softmax(-1)[list(repeated)].sum()) if repeated else 0.)
        sequence, generated, steps = list(prefix), [], []
        stop = 'horizon'
        for _ in reference:
            scores = model(torch.tensor([sequence], device=device))[0, -1].float()
            require(bool(torch.isfinite(scores).all()), 'Non-finite rollout logits')
            repeated = repeated_next_tokens(sequence[1:])
            probs = scores.softmax(-1)
            legal = scores.clone()
            legal[bos] = legal[pad] = -torch.inf
            token = int(legal.argmax())
            steps.append(dict(token_id=token, probability=float(probs[token]),
                              repeat4_probability=float(probs[list(repeated)].sum()) if repeated else 0.,
                              repeats4=token in repeated,
                              entropy=float(-(probs * scores.log_softmax(-1)).sum())))
            if token == eos:
                stop = 'eos'
                break
            sequence.append(token)
            generated.append(token)
        return dict(teacher=teacher, generated_ids=generated, rollout=steps, stop=stop)
    finally:
        model.train(was_training)


def prepare(root, manifest_path, output, per_source=8):
    require(not output.exists(), 'Use a new case directory')
    require(per_source > 0, 'per-source must be positive')
    require(sha256(manifest_path) == MANIFEST_SHA, 'Not the frozen augmented manifest')
    manifest = read_json(manifest_path)
    tok = load_text_tokenizer(root / manifest['tokenizer']['file'], expected_sha256=manifest['tokenizer']['sha256'])
    cases, split_hashes, eligible = [], {}, {}
    all_groups = {}
    for split, sources in SOURCE_SPLITS.items():
        record = manifest['split']['files'][split]
        path = root / record['file']
        require(sha256(path) == record['sha256'], 'Split hash mismatch: ' + split)
        split_hashes[split] = record['sha256']
        # Keep one deterministic row per group before encoding; selection is
        # independent of model outputs and never selects a second row by quality.
        groups = {s: {} for s in sources}
        all_groups[split] = set()
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                source, group_id = source_identity(row, split)
                if source not in groups:
                    continue
                key = (source, group_id)
                all_groups[split].add(key)
                order = hashlib.sha256(('token-fit-19326:' + row['id']).encode()).hexdigest()
                old = groups[source].get(key)
                if old is None or order < old[0]:
                    groups[source][key] = (order, row)
        for source in sources:
            pool = sorted(groups[source].values(), key=lambda pair: pair[0])
            selected = []
            considered = 0
            for _, row in pool:
                considered += 1
                ids = encode_document(tok, row['text'], manifest['tokenizer']['special_token_ids'])
                # Pick a complete Unicode/word boundary near 48 tokens.
                normalized = tok.normalizer.normalize_str(row['text'])
                cut = None
                for count in range(48, 65):
                    if len(ids) <= count + 64 + 1:
                        break
                    prefix_text = tok.decode(ids[1:count+1])
                    if ('\ufffd' not in prefix_text and normalized.startswith(prefix_text)
                            and len(prefix_text) < len(normalized)
                            and (normalized[len(prefix_text)].isspace() or normalized[len(prefix_text)] in ',.;:!?')):
                        cut = count + 1
                        break
                if cut is None:
                    continue
                selected.append(dict(id=row['id'], group_id=source_identity(row, split)[1], source=source, split=split,
                                     text=row['text'], text_sha256=hashlib.sha256(row['text'].encode()).hexdigest(),
                                     prefix_ids=ids[:cut], reference_ids=ids[cut:cut+64],
                                     prefix_text=tok.decode(ids[1:cut]), reference_text=tok.decode(ids[1:cut+64])))
                if len(selected) == per_source:
                    break
            require(len(selected) == per_source, 'Not enough eligible distinct groups: ' + source)
            cases.extend(selected)
            eligible[split + '/' + source] = dict(groups=len(pool), considered=considered, selected=len(selected))
    heldout_groups = set().union(*(v for k, v in all_groups.items() if k != 'train'))
    require(all_groups['train'].isdisjoint(heldout_groups), 'Source/group overlap between train and validation')
    design = dict(schema=1, checkpoint_sha256=REFERENCE_SHA, manifest_sha256=sha256(manifest_path),
                  tokenizer_sha256=manifest['tokenizer']['sha256'], special_ids=manifest['tokenizer']['special_token_ids'],
                  tokenizer_file=manifest['tokenizer']['file'], split_sha256=split_hashes,
                  selection='hash token-fit-19326; first row per distinct source/group; first complete word boundary at 48..64 tokens; 64 ordinary reference tokens',
                  selection_counts=eligible, cases=cases, horizon=64,
                  legacy_wiki_identity='Frozen wiki_val rows use vi.wikipedia.org URL and wiki-<article id> as source/group, matching training article IDs.',
                  reference_reason='Fixed untied LR6e-4 last.pt has lower four-domain NLL than LR3e-4, and lower news NLL than tied; no claim of generation adequacy.',
                  decoder='Raw greedy with BOS/PAD masked, EOS stop; no penalties, UTF8 constraint, resampling, or context crop. Diagnostic only.',
                  interpretation=['Rank/probability are teacher-forced reference fit, not semantic correctness.',
                                  'Read every free continuation against its prefix; reference token disagreement alone is not failure.',
                                  'Compare train/validation only within the same source and prefix/horizon protocol.',
                                  'New-publisher train has no same-publisher validation here; do not infer its generalization gap.',
                                  'Repeat4 mass includes prompt and previous continuation; it is descriptive and not a causal proof.',
                                  'No experiment or long-training gate is relaxed by this probe.'],
                  no_test_or_acceptance=True, no_weight_updates=True)
    output.mkdir(parents=True)
    (output / 'cases.json').write_text(json.dumps(design, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return design


def run(root, cases_path, checkpoint, output, device):
    require(not output.exists(), 'Use a new result directory')
    design = read_json(cases_path)
    require(sha256(checkpoint) == design['checkpoint_sha256'], 'Wrong checkpoint')
    tok = load_text_tokenizer(root / design['tokenizer_file'], expected_sha256=design['tokenizer_sha256'])
    saved = load_checkpoint(checkpoint)
    require(saved['provenance']['tokenizer_sha256'] == design['tokenizer_sha256'], 'Checkpoint tokenizer mismatch')
    model = create_model({**saved['model_config'], 'attention_backend': 'manual'}).to(device)
    model.load_state_dict(saved['model'], strict=True)
    del saved
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    specials = design['special_ids']
    for case in design['cases']:
        require(case['split'] in SOURCE_SPLITS, 'Forbidden split')
        require(hashlib.sha256(case['text'].encode()).hexdigest() == case['text_sha256'], 'Case text mismatch')
        encoded = encode_document(tok, case['text'], specials)
        require(encoded[:len(case['prefix_ids'])+len(case['reference_ids'])] == case['prefix_ids']+case['reference_ids'], 'Case token mismatch')
        measured = probe_case(model, case['prefix_ids'], case['reference_ids'], device=device,
                              bos=specials['<bos>'], eos=specials['<eos>'], pad=specials['<pad>'])
        full = tok.decode(case['prefix_ids'][1:] + measured['generated_ids'])
        rows.append(dict(id=case['id'], group_id=case['group_id'], split=case['split'], source=case['source'],
                         prefix=case['prefix_text'], reference=case['reference_text'], generated_text=full, **measured))
        print(case['split'], case['id'], measured['stop'], flush=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row['split'] + '/' + row['source']].append(row)
    aggregate = {}
    for key, group in groups.items():
        count = sum(len(r['teacher']['nll']) for r in group)
        aggregate[key] = dict(cases=len(group), targets=count,
                             mean_nll=sum(sum(r['teacher']['nll']) for r in group)/count,
                             top1=sum(sum(r['teacher']['top1_correct']) for r in group)/count,
                             top5_rank=sum(sum(r['teacher']['top5_rank']) for r in group)/count,
                             cases_with_repeated4=sum(any(s['repeats4'] for s in r['rollout']) for r in group))
    output.mkdir(parents=True)
    result = dict(cases_sha256=sha256(cases_path), checkpoint_sha256=sha256(checkpoint),
                  script_sha256=sha256(__file__), device=device, torch_version=torch.__version__,
                  no_weight_updates=True, aggregate=aggregate, rows=rows)
    (output/'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--manifest', type=Path, default=Path('outputs/continuation-news-augmentation-v2/augmented-manifest.json'))
    prep.add_argument('--per-source', type=int, default=8)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--cases', type=Path, required=True)
    run_parser.add_argument('--checkpoint', type=Path, required=True)
    run_parser.add_argument('--device', default='cuda')
    for parser in (prep, run_parser):
        parser.add_argument('--root', type=Path, default=Path('.'))
        parser.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'prepare':
        result = prepare(a.root, a.root/a.manifest, a.output, a.per_source)
        print('Locked cases:', len(result['cases']))
    else:
        run(a.root, a.cases, a.checkpoint, a.output, a.device)


if __name__ == '__main__':
    main()
