"""Verify the portable corpus through the normal CPU training data/model interfaces."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from data.restore_diverse_vi import digest as file_hash
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader


def verify(manifest_path, model_config=None):
    manifest=json.loads(manifest_path.read_bytes())
    stats=json.loads((manifest_path.parent/"stats.json").read_bytes())
    train_path=Path(manifest["split"]["files"]["train"]["file"])
    by_source, by_topic, seen=Counter(),Counter(),set()
    pages=defaultdict(set)
    heldout_urls=set()
    for name in ("val","test"):
        with Path(manifest["split"]["files"][name]["file"]).open(encoding="utf-8") as stream:
            heldout_urls.update(json.loads(line)["url"] for line in stream)
    with train_path.open(encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line)
            if row["id"] in seen or not row["url"].startswith("https://"):
                raise ValueError("Duplicate ID or missing attribution URL")
            if row["url"] in heldout_urls:
                raise ValueError("A training URL occurs in v3 evaluation")
            seen.add(row["id"])
            pages[row["source"]].add(row["url"])
            by_source[row["source"]]+=row["document_targets"]
            by_topic[row["topic"]]+=row["document_targets"]
    if by_source!=stats["tokens_by_source"] or by_topic!=stats["tokens_by_topic"]:
        raise ValueError("Per-source totals differ")
    inventories={}
    for split in ("val","test","train"):
        ds=NextTokenDataset(split,manifest_path=manifest_path)
        inventories[split]=dict(rows=ds.article_count,targets=ds.target_count,windows=len(ds))
        if split!="train":
            del ds
    if not 70_000_000<=ds.target_count<=100_000_000 or ds.target_count!=sum(by_source.values()):
        raise ValueError("Train size outside requested range or tokenizer counts differ")
    if len(ds)!=stats["windows"] or len(seen)!=ds.article_count:
        raise ValueError("Window/document counts differ")
    eos=sum(int(block.eq(1).sum()) for block in ds._token_ids.split(1_000_000))
    if eos!=len(seen):
        raise ValueError("Expected one EOS per training row")
    batch=next(iter(build_dataloader(ds,4,seed=123)))
    x,y=batch["input_ids"],batch["targets"]
    for a,b in zip(x,y):
        n=int(b.ne(-100).sum())
        if not torch.equal(a[1:n],b[:n-1]) or not a[n:].eq(2).all() or not b[n:].eq(-100).all():
            raise ValueError("Incorrect shift or right padding")
    result=dict(manifest_sha256=file_hash(manifest_path),splits=inventories,eos_targets=eos,
                unique_source_urls={k:len(v) for k,v in pages.items()},train_urls_in_v3_eval=0,
                input_shape=list(x.shape),cpu_backward=False,
                valid_batch_targets=int(y.ne(-100).sum()))
    if model_config is not None:
        from train.common import create_model

        torch.manual_seed(42)
        config=json.loads(model_config.read_bytes())
        if config["vocab_size"]!=ds.vocab_size or config["context_length"]!=ds.context_length:
            raise ValueError("Model vocabulary/context differs from the selected dataset")
        model=create_model(config)
        logits=model(x)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        if tuple(logits.shape)!=(4,ds.context_length,ds.vocab_size) or not torch.isfinite(loss):
            raise ValueError("Invalid model interface")
        result.update(logits_shape=list(logits.shape),cpu_backward=True,
                      loss=float(loss.detach()),gradient_norm=float(norm),
                      note="Random model on one CPU batch; production quality requires separate evaluation.")
    (manifest_path.parent/"loader-audit.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=Path("outputs/diverse-vi-100m/manifest.json"))
    parser.add_argument("--model-config",type=Path,
                        help="Optional model config when running against the group's model/trainer checkout")
    torch.set_num_threads(2)
    args=parser.parse_args()
    verify(args.manifest,args.model_config)
