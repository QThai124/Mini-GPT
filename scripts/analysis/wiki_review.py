"""Blind grading packets for encyclopedic continuations, and comparison of the returned labels.

  export   pair two `scripts/analysis/wiki_eval.py generate` reports into a packet with a form per grader
  compare  pass rates per grader, kappa between two graders, candidate - control by prompt
"""

import argparse
import json
from pathlib import Path
import sys

from evaluate.wiki_review import compare_labels, export_packet


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--control", type=Path, required=True)
    export.add_argument("--candidate", type=Path, required=True)
    export.add_argument("--prompts", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--packet", type=Path, required=True)
    compare.add_argument("--mapping", type=Path, required=True)
    compare.add_argument("--labels", type=Path, nargs="+", required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        result = export_packet(read(args.control), read(args.candidate), args.prompts, args.output)
    else:
        if args.output.exists():
            parser.error("Output already exists")
        result = compare_labels(args.packet, read(args.mapping), [read(path) for path in args.labels])
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                               newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
