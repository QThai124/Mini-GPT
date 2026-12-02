"""Measure corpus lengths, observed source groups and tokenizer fragmentation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics

from data.restore_diverse_vi import digest
from data.vi_tokenizer import load_text_tokenizer


def profile(manifest_path, output):
    manifest = json.loads(manifest_path.read_bytes())
    record = manifest["split"]["files"]["train"]
    train = Path(record["file"])
    if digest(train) != record["sha256"]:
        raise ValueError("Train checksum differs")
    lengths, characters, groups, urls = [], 0, set(), set()
    group_kinds = Counter()
    quotes = []
    with train.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            text = row["text"]
            lengths.append(row["document_targets"])
            characters += len(text)
            urls.add(row["url"])
            group = row.get("group_id")
            kind = "existing_group_id" if group is not None else "source_url"
            group_kinds[kind] += 1
            groups.add((row["source"], kind, str(group) if group is not None else row["url"]))
            if row["source"] == "global-asp/global-asp" and len(quotes) < 4:
                quote = re.search(r'[“"]([^”"\n]{10,100})[”"]', text)
                if quote:
                    quotes.append(dict(id=row["id"], url=row["url"], text=quote[1]))
    if len(lengths) != record["articles"] or sum(lengths) != record["expected_targets_with_eos"]:
        raise ValueError("Train inventory differs")
    config = manifest["tokenizer"]
    tokenizer = load_text_tokenizer(config["file"], expected_sha256=config["sha256"])
    probes = []
    for text in ("Nguyễn Trãi", "Hà Nội", "Anansi", "Nozibele"):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        probes.append(dict(text=text, ids=ids, pieces=[tokenizer.id_to_token(i) for i in ids],
                           token_count=len(ids), round_trip=tokenizer.decode(ids)==text))
    for quote in quotes:
        ids = tokenizer.encode(quote["text"], add_special_tokens=False).ids
        quote.update(ids=ids, token_count=len(ids), round_trip=tokenizer.decode(ids)==quote["text"])
    result = dict(manifest_sha256=digest(manifest_path), train_sha256=record["sha256"],
                  rows=len(lengths), targets=sum(lengths), characters=characters,
                  body_tokens_per_1000_characters=1000 * (sum(lengths)-len(lengths)) / characters,
                  targets_per_row=dict(min=min(lengths), median=statistics.median(lengths),
                                       p95=statistics.quantiles(lengths,n=100,method="inclusive")[94],
                                       max=max(lengths)),
                  unique_urls=len(urls), observed_groups=len(groups), group_basis_rows=dict(group_kinds),
                  group_note="Existing group_id when available, otherwise URL. Semantic story families still require review.",
                  name_probes=probes, source_dialogue_probes=quotes)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(output,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=Path("outputs/diverse-vi-100m/manifest.json"))
    parser.add_argument("--output",type=Path,default=Path("docs/data/profile-100m.json"))
    args=parser.parse_args()
    profile(args.manifest,args.output)
