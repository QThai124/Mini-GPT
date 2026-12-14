"""Bigram baseline on the v4 data, as data.run_ngram_baseline on v2.

fit:  count train pairs, choose k on val+val_new pooled, save the model and validation.json.
test: score test, test_new and the pooled pair once with the saved model (after the test-open lock).
"""

import argparse, hashlib, json, sys, time
from pathlib import Path
from data.ngram_baseline import NGram
from data.run_ngram_baseline import ALPHA, K_VALUES, read_counts

MANIFEST = "outputs/v4-wiki-r3/manifest-256.json"


def dump(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "test"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-sha256", help="required for test: hash of bigram.json.gz named in the test-open lock")
    a = p.parse_args()
    manifest_bytes = Path(MANIFEST).read_bytes()
    manifest = json.loads(manifest_bytes)
    vocab = manifest["tokenizer"]["vocab_size"]
    a.out.mkdir(parents=True, exist_ok=True)
    model_path = a.out / "bigram.json.gz"
    if a.mode == "fit":
        if model_path.exists():
            sys.exit("model exists")
        t = time.time()
        train = read_counts("train", ".", MANIFEST)
        seconds = time.time() - t
        print(f"train {train.total():,} targets, {len(train):,} pairs, {seconds:.0f} s", flush=True)
        val = {s: read_counts(s, ".", MANIFEST) for s in ("val", "val_new")}
        pooled = val["val"] + val["val_new"]
        candidates = []
        for k in K_VALUES:
            m = NGram(vocab, ALPHA, k, train)
            candidates.append({"k": k, "pooled": m.score(pooled), **{s: m.score(c) for s, c in val.items()}})
        chosen = min(candidates, key=lambda c: c["pooled"]["mean_nll"])["k"]
        model = NGram(vocab, ALPHA, chosen, train)
        provenance = {
            "data_version": manifest["version"],
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "tokenizer_sha256": manifest["tokenizer"]["sha256"],
            "split_sha256": {n: e["sha256"] for n, e in manifest["split"]["files"].items()},
            "context_length": manifest["batch_contract"]["context_length"],
        }
        model.save(model_path, provenance)
        dump(
            a.out / "validation.json",
            {
                "selection": "val+val_new pooled",
                "alpha": ALPHA,
                "k_selected": chosen,
                "candidates": candidates,
                "unigram_pooled": model.score(pooled, order=1),
                "train_targets": train.total(),
                "distinct_train_pairs": len(train),
                "train_count_seconds": seconds,
                **provenance,
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            },
        )
        print("k", chosen, {c["k"]: round(c["pooled"]["perplexity"], 3) for c in candidates})
    else:
        if (a.out / "test.json").exists():
            sys.exit("test already scored")
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != a.model_sha256:
            sys.exit("model hash differs from the lock")
        model, provenance = NGram.load(model_path)
        test = {s: read_counts(s, ".", MANIFEST) for s in ("test", "test_new")}
        result = {s: model.score(c) for s, c in test.items()}
        result["pooled"] = model.score(test["test"] + test["test_new"])
        dump(
            a.out / "test.json",
            {
                "model": "interpolated bigram",
                "k": model.k,
                "alpha": model.alpha,
                "model_sha256": a.model_sha256,
                **provenance,
                "metrics": result,
            },
        )
        print({s: round(r["perplexity"], 3) for s, r in result.items()})


if __name__ == "__main__":
    main()
