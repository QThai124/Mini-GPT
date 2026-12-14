"""Every row of the Wikipedia export's shards as one JSON line (id, title, text), on standard output.

    python dump_rows.py SHARDS_DIR | gzip -1 > rows.jsonl.gz

Read-only; needs pyarrow (the data environment)."""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

out = sys.stdout
count = 0
for shard in sorted(Path(sys.argv[1]).glob("*.parquet")):
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=["id", "title", "text"]):
        for row in batch.to_pylist():
            out.write(json.dumps({"id": str(row["id"]), "title": row["title"], "text": row["text"]}, ensure_ascii=False))
            out.write("\n")
            count += 1
print(count, "rows", file=sys.stderr)
