"""Run a new sequential control study or replay externally supplied saved inputs."""

import argparse
from pathlib import Path

from .fresh import run_fresh
from .protocol import packaged_protocol
from .verify import verify_saved


def _parser():
    parser = argparse.ArgumentParser(prog="lw-hesse controls", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fresh = commands.add_parser("fresh", help="run a new complete sequential series")
    fresh.add_argument("--output", type=Path, required=True)
    saved = commands.add_parser(
        "verify-saved", help="verify saved scores, weights and measurements"
    )
    saved.add_argument("--root", type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    p = packaged_protocol()

    if args.action == "fresh":
        run_fresh(p, args.output)
    else:
        print(f"verified {verify_saved(p, args.root)} saved observations")


if __name__ == "__main__":
    main()
