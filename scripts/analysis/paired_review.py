"""Create blank paired review forms or compare two completed independent reviews."""

import argparse
from pathlib import Path
from train.common import read_json, write_json
from evaluate.paired_review import export_packet, compare_reviews


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export')
    e.add_argument('--control', type=Path, required=True)
    e.add_argument('--candidate', type=Path, required=True)
    e.add_argument('--output', type=Path, required=True)
    e.add_argument('--purpose', choices=['mechanism_pilot', 'quality_run', 'decoding_variant'], required=True)
    c = sub.add_parser('compare')
    for arg in ('packet', 'mapping', 'review-a', 'review-b', 'output'):
        c.add_argument('--' + arg, type=Path, required=True)
    a = p.parse_args()
    if a.command == 'export':
        result = export_packet(read_json(a.control), read_json(a.candidate), a.output, purpose=a.purpose)
    else:
        if a.output.exists():
            p.error('Output already exists')
        result = compare_reviews(a.packet, a.mapping, read_json(a.review_a), read_json(a.review_b))
        write_json(a.output, result)
    print(result)


if __name__ == '__main__':
    main()
