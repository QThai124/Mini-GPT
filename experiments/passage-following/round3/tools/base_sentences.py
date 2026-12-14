"""The sentence a model writes after "<Title> là" when it reads no passage, for many titles.

    base_sentences.py titles --examples FILE --output FILE
    base_sentences.py write --bundle DIR --titles FILE --output FILE [--device cuda] [--batch 512] [--limit N]
    base_sentences.py check --bundle DIR --rows FILE --sample N [--seed 0] [--threads 4] --output FILE
    base_sentences.py manifest --titles FILE --base KEY=ROWS=CHECK [...] --tokenizer FILE --output FILE
                               [--min-same 0.99]

Run from the source root with the source root on PYTHONPATH.

"titles" keeps one row per distinct prompt of the definition examples of a passage-following training file,
in file order: the titles of training-split articles for which the tuning also shows the passage.

"write" decodes as the app does without a passage (inference.defaults.app_settings: greedy, repetition penalty
1.15, no repeated 3-gram, whole UTF-8 characters, stop at the end of a sentence, at most 48 new tokens). The
model runs on a batch of rows; every row's scores then go through the functions of evaluate.generation in the
order generate() applies them, one row at a time. Rows are written in the order of the titles file with the
token ids of the prompt and of the new tokens, so a training item can hold exactly the tokens the model chose.

"check" runs the app's own path (InferenceEngine.complete on the CPU, the path of grounded_dev.py) on a seeded
sample of the written rows and counts the rows whose new tokens and stop reason are the same.

"manifest" records the files, their counts and the checks for prompt_only_data.PromptOnlyDataset; it is not
written when less than the share --min-same of a model's checked rows are the app's.
"""
import argparse
import codecs
import collections
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_once(path, text):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def titles(args):
    rows, seen = [], set()
    for row in read_rows(args.examples):
        if row["kind"] != "definition" or row["prompt"] in seen:
            continue
        if row["prompt"] != row["prompt"].strip() or not row["prompt"].endswith(" là"):
            raise SystemExit(f"Unexpected prompt: {row['prompt']!r}")
        seen.add(row["prompt"])
        rows.append({"id": row["article_id"], "title": row["title"], "prompt": row["prompt"]})
    write_once(args.output, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(json.dumps({"titles": len(rows), "examples_sha256": sha(args.examples), "sha256": sha(args.output)}))


def write(args):
    import torch
    from evaluate.generation import filter_logits, repetition_logits
    from evaluate.utf8 import UTF8Constraint, byte_level_tokens
    from inference.defaults import app_settings
    from inference.engine import InferenceEngine

    if Path(args.output).exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    engine = InferenceEngine(Path(args.bundle), device=args.device, threads=args.threads)
    model, tokenizer = engine.model, engine.tokenizer
    special = engine.manifest["tokenizer"]["special_token_ids"]
    bos, eos, pad = (special[key] for key in ("<bos>", "<eos>", "<pad>"))
    config = app_settings(engine.manifest["batch_contract"]["context_length"])
    if (not config.greedy or not config.valid_utf8 or not config.stop_at_sentence_end or config.subject_contrast
            or config.repetition_scope != "sequence" or config.top_k or config.top_p != 1):
        raise SystemExit("The app's decoding is not the one this tool follows")
    rows = read_rows(args.titles)[:args.limit]
    raw_tokens = byte_level_tokens(tokenizer)
    first = UTF8Constraint(tokenizer)
    masks = {}

    def constraint():
        """A new UTF-8 state that shares the vocabulary tables of ``first``."""
        state = object.__new__(UTF8Constraint)
        state.tokens, state.full_byte_coverage = first.tokens, first.full_byte_coverage
        state._completion_cache = first._completion_cache
        state.decoder = codecs.getincrementaldecoder("utf-8")("strict")
        return state

    def allowed(state, remaining):
        """UTF8Constraint.allowed as a tensor; it depends on the pending bytes and the tokens left only."""
        key = (state.decoder.getstate()[0], remaining)
        if key not in masks:
            masks[key] = torch.tensor(state.allowed(remaining_tokens=remaining), dtype=torch.bool)
        return masks[key]

    began, out = time.time(), []
    for start in range(0, len(rows), args.batch):
        batch = []
        for row in rows[start:start + args.batch]:
            prompt = row["prompt"]
            if prompt.endswith(" "):
                raise SystemExit("A prompt ends in a space; the app would join it to the next word")
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            if not ids or not set(ids).isdisjoint((bos, eos, pad)):
                raise SystemExit(f"Unusable prompt: {prompt!r}")
            batch.append({"row": row, "prompt_ids": ids, "sequence": [bos, *ids], "generated": [],
                          "utf8": constraint(), "stop": None})
        for position in range(config.max_new_tokens):
            live = [item for item in batch if item["stop"] is None]
            if not live:
                break
            width = max(len(item["sequence"]) for item in live)
            if width > config.context_length:
                raise SystemExit("A row is longer than the model context")
            x = torch.full((len(live), width), pad, dtype=torch.long)
            for index, item in enumerate(live):
                x[index, :len(item["sequence"])] = torch.tensor(item["sequence"], dtype=torch.long)
            with torch.no_grad():
                scores = model(x.to(engine.device))
            last = torch.tensor([len(item["sequence"]) - 1 for item in live], device=scores.device)
            scores = scores[torch.arange(len(live), device=scores.device), last].float().cpu()
            for item, logits in zip(live, scores):
                # From here on: the steps of evaluate.generation.generate for one row, in its order.
                if not torch.isfinite(logits).all():
                    raise SystemExit("Non-finite generation logits")
                logits = repetition_logits(logits, item["sequence"][1:], config, None)
                logits[bos] = logits[pad] = -torch.inf
                utf8 = item["utf8"]
                logits.masked_fill_(~allowed(utf8, config.max_new_tokens - position), -torch.inf)
                if not utf8.complete:
                    logits[eos] = -torch.inf
                token = int(filter_logits(logits, config).argmax())
                if token == eos:
                    item["stop"] = "eos"
                    continue
                if item["generated"] and utf8.complete:
                    head = raw_tokens[token]
                    tail = b"".join(raw_tokens[t] for t in item["generated"][-4:]).decode("utf-8", "ignore")
                    tail = tail.rstrip("\"')”’")
                    if head.startswith(b"\n") or (head.startswith(b" ") and tail.endswith((".", "!", "?", "…"))):
                        item["stop"] = "sentence_end"
                        continue
                item["generated"].append(token)
                item["sequence"].append(token)
                utf8.accept(token)
        for item in batch:
            prompt_text = tokenizer.decode(item["prompt_ids"])
            text = tokenizer.decode(item["prompt_ids"] + item["generated"])
            if not text.startswith(prompt_text):
                raise SystemExit("Decoded output did not preserve the prompt")
            out.append({**item["row"], "prompt_ids": item["prompt_ids"], "response_ids": item["generated"],
                        "response": text[len(prompt_text):], "stop": item["stop"] or "max_new_tokens"})
        if (start // args.batch) % 10 == 0:
            print(f"{len(out)} rows, {time.time() - began:.0f} s", flush=True)
    write_once(args.output, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out))
    report = {"rows": len(out), "seconds": round(time.time() - began, 1), "device": str(engine.device),
              "bundle": engine.info["name"], "weights_sha256": engine.info["files"]["model.pt"],
              "checkpoint_sha256": engine.info["checkpoint_sha256"],
              "tokenizer_sha256": engine.info["files"]["tokenizer.json"], "decoding": asdict(config),
              "stops": dict(collections.Counter(row["stop"] for row in out)),
              "empty": sum(not row["response_ids"] for row in out), "titles_sha256": sha(args.titles),
              "limit": args.limit, "batch": args.batch, "tool_sha256": sha(__file__), "sha256": sha(args.output)}
    write_once(str(args.output) + ".report.json", json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({key: report[key] for key in ("rows", "seconds", "stops", "empty", "sha256")}))


def check(args):
    from inference.defaults import app_settings
    from inference.engine import InferenceEngine

    if Path(args.output).exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    engine = InferenceEngine(Path(args.bundle), device="cpu", threads=args.threads)
    config = app_settings(engine.manifest["batch_contract"]["context_length"])
    rows = read_rows(args.rows)
    sample = random.Random(args.seed).sample(range(len(rows)), min(args.sample, len(rows)))
    same, differ = 0, []
    for index in sample:
        row = rows[index]
        result = engine.complete(row["prompt"], config)
        if result["new_token_ids"] == row["response_ids"] and result["stop"] == row["stop"] \
                and result["continuation"] == row["response"]:
            same += 1
        else:
            agree = 0
            for a, b in zip(result["new_token_ids"], row["response_ids"]):
                if a != b:
                    break
                agree += 1
            differ.append({"prompt": row["prompt"], "written": row["response"], "app": result["continuation"],
                           "stops": [row["stop"], result["stop"]], "same_tokens_before": agree})
    report = {"schema": "base-sentences-check-v1", "bundle": engine.info["name"],
              "weights_sha256": engine.info["files"]["model.pt"], "rows_sha256": sha(args.rows),
              "sample": len(sample), "seed": args.seed, "same": same, "differ": differ,
              "reference": "InferenceEngine.complete on the CPU with inference.defaults.app_settings"}
    write_once(args.output, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"bundle": report["bundle"], "sample": len(sample), "same": same, "differ": len(differ)}))


def manifest(args):
    bases = {}
    for item in args.base:
        key, rows_path, check_path = item.split("=")
        rows = read_rows(rows_path)
        report = json.loads(Path(rows_path + ".report.json").read_text(encoding="utf-8"))
        checked = json.loads(Path(check_path).read_text(encoding="utf-8"))
        if report["sha256"] != sha(rows_path) or checked["rows_sha256"] != report["sha256"] \
                or checked["weights_sha256"] != report["weights_sha256"] or report["titles_sha256"] != sha(args.titles) \
                or report["limit"] is not None:
            raise SystemExit(f"{key}: the rows, their report and their check do not belong together")
        if checked["same"] < args.min_same * checked["sample"]:
            raise SystemExit(f"{key}: only {checked['same']} of {checked['sample']} checked rows are the app's")
        kept = [row for row in rows if row["response_ids"]]
        bases[key] = {"file": Path(rows_path).name, "sha256": report["sha256"], "rows": len(rows),
                      "items": len(kept),
                      "targets": sum(len(row["response_ids"]) + (row["stop"] == "eos") for row in kept),
                      "stops": report["stops"], "empty": report["empty"], "bundle": report["bundle"],
                      "weights_sha256": report["weights_sha256"], "checkpoint_sha256": report["checkpoint_sha256"],
                      "written_on": report["device"], "tool_sha256": report["tool_sha256"],
                      "check": {"file": Path(check_path).name, "sha256": sha(check_path), "sample": checked["sample"],
                                "same": checked["same"], "min_same_share": args.min_same,
                                "reference": checked["reference"]}}
        decoding, tokenizer_sha = report["decoding"], report["tokenizer_sha256"]
    if sha(args.tokenizer) != tokenizer_sha:
        raise SystemExit("The tokenizer file is not the one of the bundles")
    record = {
        "version": "prompt-only-v1", "task": "prompt_without_passage",
        "tokenizer": {"file": args.tokenizer, "sha256": tokenizer_sha},
        "batch_contract": {"context_length": decoding["context_length"], "target_ignore_index": -100},
        "titles": {"file": Path(args.titles).name, "sha256": sha(args.titles), "rows": len(read_rows(args.titles)),
                   "source": "distinct prompts of the definition examples of the passage-following training file"},
        "layout": "tokens: <bos>, prompt, the new tokens the model itself wrote after the prompt with the app's "
                  "decoding and no passage; <eos> follows only where the model itself ended with it; loss on "
                  "the new tokens (and that <eos>) only; rows without a new token are left out",
        "decoding": decoding, "bases": bases}
    write_once(args.output, json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({key: {k: v[k] for k in ("items", "targets", "stops", "empty")} | {"check": v["check"]["same"]}
                      for key, v in bases.items()}, ensure_ascii=False))
    print(args.output, sha(args.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("titles")
    p.add_argument("--examples", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(run=titles)
    p = commands.add_parser("write")
    p.add_argument("--bundle", required=True)
    p.add_argument("--titles", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.set_defaults(run=write)
    p = commands.add_parser("check")
    p.add_argument("--bundle", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--sample", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", required=True)
    p.set_defaults(run=check)
    p = commands.add_parser("manifest")
    p.add_argument("--titles", required=True)
    p.add_argument("--base", nargs="+", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--min-same", type=float, default=0.99)
    p.add_argument("--output", required=True)
    p.set_defaults(run=manifest)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
