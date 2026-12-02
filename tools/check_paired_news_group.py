"""Check the actual source pools with a separate checkout of the group's code."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group-root", type=Path, required=True)
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--seed", type=int, default=19113)
    a = p.parse_args()
    root, group = a.project_root.resolve(), a.group_root.resolve()
    # Standalone script, before any data/model import: use the group's actual modules.
    sys.path.insert(0, str(group))
    import torch
    from data.matched_replay_dataset import MatchedReplayDataset
    from data.next_token_loader import build_dataloader
    from data.packed_continuation_dataset import PackedContinuationDataset
    from train.common import create_model

    torch.set_num_threads(2)
    torch.manual_seed(42)
    source = {}
    paths = {}
    for name in ("narrative", "control"):
        path = Path("datasets/paired-news-20261202")/name/"manifest.json"
        paths[name] = dict(path=path.as_posix(), sha256=digest(root/path))
        source[name] = PackedContinuationDataset(project_root=root, manifest_path=path, full_batch_size=1)
        if source[name].target_count != 32768 or len(source[name]) != 128:
            raise ValueError("Group loader counted a different source budget")
    for attr in ("context_length", "ignore_index", "vocab_size", "special_token_ids"):
        if getattr(source["narrative"], attr) != getattr(source["control"], attr):
            raise ValueError("Arm interface mismatch")

    class ReplayFixture:
        """Synthetic replay tests the sampler only; it is not the parent's corpus."""
        split = "train"
        context_length = 256
        ignore_index = -100
        vocab_size = 8192
        special_token_ids = dict(source["narrative"].special_token_ids)

        def __len__(self):
            return 10000

        def __getitem__(self, index):
            return dict(input_ids=torch.full((256,), 10, dtype=torch.long),
                        targets=torch.full((256,), 10, dtype=torch.long))

    mixtures, result = {}, {}
    for name, pool in source.items():
        mix = MatchedReplayDataset(ReplayFixture(), pool, total_blocks=4096,
                                    seed=a.seed, source_every=16)
        mixtures[name] = mix
        for i in range(len(pool)):
            item = pool[i]
            if not torch.equal(item["input_ids"][1:], item["targets"][:-1]):
                raise ValueError("Actual group source labels are not next-token shifted")
        targets = 0
        for batch in build_dataloader(mix, batch_size=32, seed=42):
            if batch["input_ids"].shape != (32, 256) or (batch["targets"] == -100).any():
                raise ValueError("Mixture loader contract differs")
            targets += batch["targets"].numel()
        result[name] = dict(source=mix.exposure_summary()["source"],
            mixture_targets_loaded=targets, replay_fixture=True)
        if (result[name]["source"]["max_presentations_per_pool_block"] != 2
                or result[name]["source"]["planned_target_presentations"] != 65536):
            raise ValueError("Exposure differs from the 128-update design")
    if mixtures["narrative"].replay_plan_sha256 != mixtures["control"].replay_plan_sha256:
        raise ValueError("Paired replay plans differ")

    model_path = group/"configs/continuation/model.json"
    config = json.loads(model_path.read_bytes())
    model = create_model(config)
    batch = next(iter(build_dataloader(source["narrative"], batch_size=2, seed=42)))
    model.train()
    logits = model(batch["input_ids"])
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 8192), batch["targets"].reshape(-1), ignore_index=-100)
    loss.backward()
    if not torch.isfinite(loss) or not all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):
        raise ValueError("Non-finite loss or gradient")
    record = dict(group_commit=subprocess.check_output(["git", "-C", str(group), "rev-parse", "HEAD"], text=True).strip(),
        python=sys.version.split()[0], torch=torch.__version__, source_manifests=paths,
        group_module_sha256={name:digest(group/name) for name in (
            "data/next_token_dataset.py", "data/packed_continuation_dataset.py", "data/matched_replay_dataset.py",
            "data/next_token_loader.py", "train/paired_continuation.py")},
        seed=a.seed, total_blocks=4096, source_every=16, pools=result,
        replay_plans_equal=True, replay_is_synthetic_fixture=True,
        actual_parent_replay_or_private_evaluation_tested=False,
        random_model_check=dict(config_sha256=digest(model_path),parameters=sum(v.numel() for v in model.parameters()),
            input_shape=list(batch["input_ids"].shape),logits_shape=list(logits.shape),loss=loss.item(),finite_gradients=True),
        pretrained_checkpoint_loaded=False, optimizer_steps=0, model_quality_conclusion=None)
    out = root/"datasets/paired-news-20261202/group-loader-check.json"
    out.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(dict(pools=result, random_loss=loss.item(), group_commit=record["group_commit"])))


if __name__ == "__main__":
    main()
