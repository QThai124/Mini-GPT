"""Locked paired continuation runs with explicit source dose and observed accounting."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json

import torch
from torch.utils.data import Dataset

from data.matched_replay_dataset import MatchedReplayDataset
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader
from data.packed_continuation_dataset import PackedContinuationDataset
from data.vi_tokenizer import load_text_tokenizer
from evaluate.generation import GenerationConfig, generate
from evaluate.metrics import evaluate
from train.checkpoint import load_checkpoint
from train.common import (
    create_model,
    data_provenance,
    file_hash,
    read_json,
    seed_everything,
    source_provenance,
    write_json,
)
from train.runtime import prepare_cuda_environment
from train.trainer import TrainConfig, train_model


def checked_file(root, record):
    path = Path(root) / record['path']
    if file_hash(path) != record['sha256']:
        raise ValueError('Input checksum mismatch: ' + str(path))
    return path


def validate_contract(contract):
    if contract.get('schema') != 1 or contract.get('mode') not in ('mechanism_pilot', 'quality_run'):
        raise ValueError('Unknown paired-run contract')
    if type(contract.get('source_every')) is not int or contract['source_every'] != 16:
        raise ValueError('This design requires explicit source_every=16')
    if set(contract['source_manifests']) != {'control', 'candidate'}:
        raise ValueError('Both named source pools are required')
    settings = TrainConfig(**contract['train'])
    if settings.epochs != 1 or settings.grad_accumulation != 1 or settings.batch_size != 32:
        raise ValueError('Paired budget requires one full epoch, batch32, accumulation1')
    if settings.max_steps is None or settings.max_steps * settings.batch_size % contract['source_every']:
        raise ValueError('Incomplete source dose')
    if contract['mode'] == 'mechanism_pilot':
        if settings.max_steps != 8:
            raise ValueError('Mechanism pilot is bounded to 8 updates')
    else:
        if settings.max_steps != 128:
            raise ValueError('Quality screen must retain the locked 128-update budget')
        if not contract.get('admission'):
            raise ValueError('Quality run requires admitted and matched data evidence')
    if type(contract.get('data_selection_seed')) is not int or contract['data_selection_seed'] < 0:
        raise ValueError('Invalid data selection seed')
    if contract['model']['context_length'] != 256:
        raise ValueError('Locked context is 256')
    if contract['train'].get('loss_reduction', 'token_mean') != 'token_mean' or contract['train'].get(
        'unlikelihood_weight', 0
    ):
        raise ValueError('Do not change the training objective in this data comparison')
    return settings


def load_contract(root, path):
    root = Path(root)
    contract = read_json(path)
    settings = validate_contract(contract)
    for record in [
        contract['parent'],
        contract['replay_manifest'],
        contract['design'],
        *contract['source_manifests'].values(),
        *contract['evaluation'].values(),
    ]:
        checked_file(root, record)
    design = read_json(checked_file(root, contract['design']))
    validate_design(contract, settings, design)
    manifests = checked_manifests(root, contract)
    if manifests['replay']['tokenizer']['sha256'] != design['tokenizer_sha256']:
        raise ValueError('Replay tokenizer differs from the locked design')
    actual = source_provenance(root, schema=2)
    if actual['source_sha256'] != contract['source_sha256']:
        raise ValueError('Executable source differs from locked snapshot')
    if contract['mode'] == 'quality_run':
        admission = read_json(checked_file(root, contract['admission']))
        expected = {arm: record['sha256'] for arm, record in contract['source_manifests'].items()}
        if (
            admission.get('schema') != 'matched-source-admission-v1'
            or admission.get('source_manifest_sha256') != expected
            or admission.get('replay_manifest_sha256') != contract['replay_manifest']['sha256']
            or admission.get('design_sha256') != contract['design']['sha256']
            or admission.get('status') != 'reviewed_for_quality_comparison'
            or not admission.get('reviewer')
            or not admission.get('evidence')
        ):
            raise ValueError('Admission does not bind this data pair and design')
        for record in admission['evidence']:
            checked_file(root, record)
    return contract, settings, actual


def validate_design(contract, settings, design):
    """Bind runtime settings to the reviewed design; a pilot is not a quality run."""
    common = design.get('common_settings', {})

    def require(name, actual, expected):
        if actual != expected or (isinstance(actual, bool) != isinstance(expected, bool)):
            raise ValueError('Run differs from locked design: ' + name)

    for name in (
        'learning_rate',
        'warmup_steps',
        'min_lr_ratio',
        'weight_decay',
        'clip_norm',
        'batch_size',
        'grad_accumulation',
        'epochs',
        'deterministic',
    ):
        require(name, getattr(settings, name), common.get(name))
    require('betas', [settings.adam_beta1, settings.adam_beta2], common.get('betas'))
    require('tf32', settings.allow_tf32, common.get('tf32'))
    require('source_every', contract['source_every'], common.get('source_every'))
    require('data_selection_seed', contract['data_selection_seed'], common.get('data_selection_seed'))
    seeds = [common.get('training_seed')]
    if 'second_training_seed' in common:
        seeds.append(common['second_training_seed'])
    if type(settings.seed) is not int or settings.seed not in seeds:
        raise ValueError('Run differs from locked design: training_seed')
    require('model', contract['model'], design.get('model'))
    require('context', contract['model']['context_length'], common.get('context'))
    require('dropout', contract['model'].get('dropout'), common.get('dropout'))
    require('optimizer', 'AdamW', common.get('optimizer'))
    require('post_initialization_seed_offset', 1, common.get('post_initialization_seed_offset'))
    require('fresh_optimizer_for_both', True, common.get('fresh_optimizer_for_both'))
    require('parent_weights_identical', True, common.get('parent_weights_identical'))
    # CPU/FP32 is a mechanism check only; GPU pilots keep the design precision.
    cpu_pilot = contract['mode'] == 'mechanism_pilot' and settings.device == 'cpu'
    require('precision', settings.precision, 'fp32' if cpu_pilot else common.get('precision'))
    require('updates', 128, common.get('updates'))
    total = common['updates'] * settings.batch_size * contract['model']['context_length']
    require('total_target_presentations_per_arm', total, common.get('total_target_presentations_per_arm'))
    source = total // contract['source_every']
    require('source_target_presentations_per_arm', source, common.get('source_target_presentations_per_arm'))
    require('replay_target_presentations_per_arm', total - source, common.get('replay_target_presentations_per_arm'))
    if contract['mode'] == 'quality_run':
        require('launch_allowed', True, design.get('launch_allowed'))


def checked_manifests(root, contract):
    """Check tokenizer identity before materializing any training pool."""
    records = {'replay': contract['replay_manifest'], **contract['source_manifests']}
    manifests = {name: read_json(checked_file(root, record)) for name, record in records.items()}
    replay = manifests['replay']['tokenizer']
    for name, manifest in manifests.items():
        tokenizer = manifest['tokenizer']
        for key in ('sha256', 'vocab_size', 'special_token_ids'):
            if tokenizer[key] != replay[key]:
                raise ValueError(f'{name} tokenizer differs from replay: {key}')
        checked_file(root, {'path': tokenizer['file'], 'sha256': tokenizer['sha256']})
        batch = manifest['batch_contract']
        if (
            batch['context_length'] != contract['model']['context_length']
            or batch['target_ignore_index'] != -100
            or batch.get('padding_side', 'right') != 'right'
        ):
            raise ValueError(f'{name} batch contract differs from model')
        if (
            tokenizer['vocab_size'] != contract['model']['vocab_size']
            or tokenizer['special_token_ids'].get('<pad>') != contract['model']['pad_token_id']
        ):
            raise ValueError(f'{name} tokenizer dimensions differ from model')
    return manifests


def paired_data(root, contract, cache=None):
    settings = validate_contract(contract)
    checked_manifests(root, contract)
    replay = PackedContinuationDataset(
        project_root=root,
        manifest_path=contract['replay_manifest']['path'],
        full_batch_size=1,
        token_cache_directory=cache,
    )
    arms = {}
    for arm, record in contract['source_manifests'].items():
        source = PackedContinuationDataset(
            project_root=root, manifest_path=record['path'], full_batch_size=1, token_cache_directory=cache
        )
        arms[arm] = MatchedReplayDataset(
            replay,
            source,
            total_blocks=settings.max_steps * settings.batch_size,
            seed=contract['data_selection_seed'],
            source_every=contract['source_every'],
        )
        # Inspect every packed source block, including those not visited in a small pilot.
        for i in range(len(source)):
            row = source[i]
            if (
                row['targets'].numel() != 256
                or (row['targets'] == source.ignore_index).any()
                or not torch.equal(row['input_ids'][1:], row['targets'][:-1])
                or row['input_ids'].min() < 0
                or row['targets'].min() < 0
                or row['input_ids'].max() >= source.vocab_size
                or row['targets'].max() >= source.vocab_size
            ):
                raise ValueError('Source packing contract failed')
        if (
            contract['mode'] == 'quality_run'
            and arms[arm].exposure_summary()['source']['max_presentations_per_pool_block'] > 2
        ):
            raise ValueError('Source exposure exceeds the reviewed two-visit constraint')
    left, right = arms['control'], arms['candidate']
    if left.replay_plan_sha256 != right.replay_plan_sha256:
        raise ValueError('Paired replay differs')
    # Check every consumed block, not only metadata or a planned histogram.
    for i, (kind, position) in enumerate(left.plan):
        a, b = left[i], right[i]
        if kind == 'replay':
            if right.plan[i] != (kind, position) or any(not torch.equal(a[k], b[k]) for k in ('input_ids', 'targets')):
                raise ValueError('Paired replay content differs')
    return arms


class ObservedMixture(Dataset):
    """Count only blocks actually requested by the trainer, after preflight."""

    def __init__(self, mixture):
        self.mixture = mixture
        for key in ('context_length', 'ignore_index', 'special_token_ids', 'vocab_size', 'target_count', 'split'):
            setattr(self, key, getattr(mixture, key))
        self.observed_indices = []

    def __len__(self):
        return len(self.mixture)

    def __getitem__(self, index):
        row = self.mixture[index]
        self.observed_indices.append(int(index))
        return row

    def receipt(self, settings, start_step, end_step):
        order = torch.randperm(len(self), generator=torch.Generator().manual_seed(settings.seed)).tolist()
        expected = order[start_step * settings.batch_size : end_step * settings.batch_size]
        if self.observed_indices != expected:
            raise ValueError('Observed training order differs from locked epoch plan')
        counts = Counter(self.mixture.plan[i][0] for i in self.observed_indices)
        visits = {
            kind: Counter(self.mixture.plan[i][1] for i in self.observed_indices if self.mixture.plan[i][0] == kind)
            for kind in ('source', 'replay')
        }
        return dict(
            start_step=start_step,
            end_step=end_step,
            indices=self.observed_indices,
            source_targets=counts['source'] * self.context_length,
            replay_targets=counts['replay'] * self.context_length,
            total_targets=len(self.observed_indices) * self.context_length,
            visited_blocks={kind: dict(sorted(c.items())) for kind, c in visits.items()},
        )


def run_arm(root, contract_path, arm, run_dir, *, cache=None, resume=None, stop_after_steps=None):
    root, run_dir = Path(root), Path(run_dir)
    contract, settings, source_identity = load_contract(root, contract_path)
    if arm not in contract['source_manifests']:
        raise ValueError('Unknown arm')
    if resume is None and run_dir.exists():
        raise ValueError('New run requires a new output directory')
    if settings.device == 'cuda':
        prepare_cuda_environment()  # Before seeding, capability queries or model transfer.
    torch.set_num_threads(2)
    pools = paired_data(root, contract, cache)
    mixture = pools[arm]
    parent = load_checkpoint(checked_file(root, contract['parent']))
    if parent['model_config'] != contract['model']:
        raise ValueError('Parent model configuration mismatch')
    replay_manifest = read_json(root / contract['replay_manifest']['path'])
    if parent['provenance']['tokenizer_sha256'] != replay_manifest['tokenizer']['sha256']:
        raise ValueError('Parent tokenizer differs')
    if parent['state']['step'] != 20000 or parent['state']['tokens_seen'] != 163840000:
        raise ValueError('Unexpected starting checkpoint')
    seed_everything(settings.seed)
    model = create_model(contract['model'])
    model.load_state_dict(parent['model'], strict=True)
    del parent
    seed_everything(settings.seed + 1)
    provenance = {
        **data_provenance(root, contract['replay_manifest']['path']),
        **source_identity,
        'purpose': contract['mode'],
        'arm': arm,
        'contract_sha256': file_hash(contract_path),
        'parent_checkpoint_sha256': contract['parent']['sha256'],
        'design_sha256': contract['design']['sha256'],
        'source_manifest_sha256': contract['source_manifests'][arm]['sha256'],
        'source_every': contract['source_every'],
        'data_selection_seed': contract['data_selection_seed'],
        'same_post_initialization_rng_seed': settings.seed + 1,
        'mixture_plan_sha256': mixture.plan_sha256,
        'replay_plan_sha256': mixture.replay_plan_sha256,
        'planned_exposure': mixture.exposure_summary(),
    }
    start_step = load_checkpoint(resume)['state']['step'] if resume else 0
    observed = ObservedMixture(mixture)
    val = NextTokenDataset('val', root, manifest_path=contract['replay_manifest']['path'], token_cache_directory=cache)
    result = train_model(
        model,
        observed,
        build_dataloader(val, batch_size=32),
        settings,
        run_dir,
        provenance,
        contract['model'],
        resume=resume,
        stop_after_steps=stop_after_steps,
    )
    end_step = result['state']['step']
    accounting = observed.receipt(settings, start_step, end_step)
    if result['state']['tokens_seen'] != end_step * settings.batch_size * mixture.context_length:
        raise ValueError('Trainer target counter differs from actual full-block budget')
    receipt_path = run_dir / f'consumed-{start_step:04d}-{end_step:04d}.json'
    if receipt_path.exists():
        raise ValueError('Do not overwrite consumption evidence')
    write_json(receipt_path, accounting)
    write_json(
        run_dir / 'pair-plan.json',
        {
            'source_every': contract['source_every'],
            'replay_plan_sha256': mixture.replay_plan_sha256,
            'arms': {
                name: {'plan_sha256': data.plan_sha256, 'exposure': data.exposure_summary()}
                for name, data in pools.items()
            },
            'quality_claim_allowed': contract['mode'] == 'quality_run',
        },
    )
    return result


def same_state(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


def verify_resume(full_dir, resumed_dir):
    full_dir, resumed_dir = Path(full_dir), Path(resumed_dir)
    a, b = load_checkpoint(full_dir / 'last.pt'), load_checkpoint(resumed_dir / 'last.pt')
    checks = {k: same_state(a[k], b[k]) for k in ('model', 'optimizer', 'schedule', 'rng', 'provenance', 'runtime')}
    checks['state'] = {k: v for k, v in a['state'].items() if k != 'elapsed_seconds'} == {
        k: v for k, v in b['state'].items() if k != 'elapsed_seconds'
    }

    def logs(path):
        return [json.loads(line) for line in (path / 'metrics.jsonl').read_text().splitlines()]

    left, right = logs(full_dir), logs(resumed_dir)
    checks['all_update_metrics'] = [
        {k: row[k] for k in ('step', 'epoch', 'tokens_seen', 'learning_rate', 'gradient_norm', 'train')} for row in left
    ] == [
        {k: row[k] for k in ('step', 'epoch', 'tokens_seen', 'learning_rate', 'gradient_norm', 'train')}
        for row in right
    ]

    def consumed(path):
        rows = [read_json(p) for p in sorted(path.glob('consumed-*.json'))]
        return rows, [i for row in rows for i in row['indices']]

    full_rows, full_order = consumed(full_dir)
    resumed_rows, resumed_order = consumed(resumed_dir)
    checks['observed_order'] = full_order == resumed_order and bool(full_order)
    for key in ('total_targets', 'source_targets', 'replay_targets'):
        checks[key] = sum(r[key] for r in full_rows) == sum(r[key] for r in resumed_rows)
    if not all(checks.values()):
        raise ValueError('Resume verification failed: ' + json.dumps(checks))
    return {
        'checks': checks,
        'steps': a['state']['step'],
        'targets': a['state']['tokens_seen'],
        'source_targets': sum(r['source_targets'] for r in full_rows),
        'replay_targets': sum(r['replay_targets'] for r in full_rows),
        'quality_improvement_claim': False,
    }


def collect_results(root, contract_path, checkpoint, output, *, cache=None):
    root, output = Path(root), Path(output)
    contract, settings, _ = load_contract(root, contract_path)
    if output.exists():
        raise ValueError('Result directory already exists')
    if settings.device == 'cuda':
        prepare_cuda_environment()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    saved = load_checkpoint(checkpoint)
    if (
        saved['provenance']['contract_sha256'] != file_hash(contract_path)
        or saved['state']['step'] != settings.max_steps
    ):
        raise ValueError('Only the locked final checkpoint can be collected')
    manifest = read_json(root / contract['replay_manifest']['path'])
    spec = read_json(checked_file(root, contract['evaluation']['development']))
    fairy = read_json(checked_file(root, contract['evaluation']['fairytale']))
    native = read_json(checked_file(root, contract['evaluation']['native']))
    prompts = spec['development'] + spec['regression'] + fairy['prompts'] + native['prompts']
    if len(prompts) != 56 or len({p['id'] for p in prompts}) != 56:
        raise ValueError('Expected all 56 non-acceptance prompts')
    model = create_model({**saved['model_config'], 'attention_backend': 'manual'}).to(settings.device)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    tokenizer = load_text_tokenizer(
        root / manifest['tokenizer']['file'], expected_sha256=manifest['tokenizer']['sha256']
    )
    generation = GenerationConfig(**spec['generation'])
    rows = [
        {
            **generate(
                model,
                tokenizer,
                p['prompt'],
                generation,
                special_ids=manifest['tokenizer']['special_token_ids'],
                device=settings.device,
            ),
            **p,
        }
        for p in prompts
    ]
    metrics = {}
    for split in ('val', 'news_val', 'wiki_val', 'fairy_val'):
        data = NextTokenDataset(
            split, root, manifest_path=contract['replay_manifest']['path'], token_cache_directory=cache
        )
        metrics[split] = evaluate(
            model, build_dataloader(data, batch_size=32), device=settings.device, expected_targets=data.target_count
        )
    output.mkdir(parents=True)
    write_json(output / 'samples.json', rows)
    write_json(
        output / 'metrics.json',
        dict(
            metrics=metrics,
            samples=56,
            acceptance=False,
            generation=asdict(generation),
            checkpoint_sha256=file_hash(checkpoint),
            contract_sha256=file_hash(contract_path),
            provenance=saved['provenance'],
            parent_targets=163840000,
            additional_targets=saved['state']['tokens_seen'],
            device=settings.device,
            attention_backend='manual',
            precision='fp32',
            tf32=False,
            historical_comparison_allowed=contract['mode'] == 'quality_run',
            human_review_received=False,
        ),
    )
    return {'samples': 56, 'splits': list(metrics), 'human_review_received': False}
