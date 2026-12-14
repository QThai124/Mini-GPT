"""Run one locked paired pilot arm, collect outputs, or verify exact resume."""

import argparse
from pathlib import Path
from train.common import write_json
from train.paired_continuation import run_arm, collect_results, verify_resume


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('train', 'collect'):
        p = sub.add_parser(command)
        p.add_argument('--contract', type=Path, required=True)
        p.add_argument('--root', type=Path, default=Path('.'))
        p.add_argument('--cache', type=Path)
        if command == 'train':
            p.add_argument('--arm', choices=['control', 'candidate'], required=True)
            p.add_argument('--run-dir', type=Path, required=True)
            p.add_argument('--resume', type=Path)
            p.add_argument('--stop-after-steps', type=int)
        else:
            p.add_argument('--checkpoint', type=Path, required=True)
            p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('verify-resume')
    p.add_argument('--full', type=Path, required=True)
    p.add_argument('--resumed', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'train':
        result = run_arm(
            args.root,
            args.contract,
            args.arm,
            args.run_dir,
            cache=args.cache,
            resume=args.resume,
            stop_after_steps=args.stop_after_steps,
        )
    elif args.command == 'collect':
        result = collect_results(args.root, args.contract, args.checkpoint, args.output, cache=args.cache)
    else:
        if args.output.exists():
            parser.error('Verification output already exists')
        result = verify_resume(args.full, args.resumed)
        write_json(args.output, result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
