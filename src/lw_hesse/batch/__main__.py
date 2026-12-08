"""Offline batch CLI."""

import argparse
import sys
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(
        prog="lw-hesse batch", description="Train and measure MLPs on selected datasets"
    )
    parser.add_argument(
        "--list", action="store_true", help="List configured datasets and variants"
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Dataset name; repeat, or use all",
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="no, sure, huge; repeat, or use all",
    )
    parser.add_argument(
        "--profile",
        choices=("configured", "observed"),
        default="configured",
        help="use configured widths (default) or dimensions observed in saved weights",
    )
    parser.add_argument("--cohort", choices=("all", "complete"), default="all")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print selection without loading data"
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--class-policy", choices=("strict", "fit-labels"), default="strict"
    )
    parser.add_argument(
        "--adapt-output",
        action="store_true",
        help="Allow output dimension to increase for encoded classes",
    )
    parser.add_argument("--hessian", choices=("compact", "dense"), default="compact")
    parser.add_argument("--dense-max-parameters", type=int, default=1024)
    parser.add_argument(
        "--smoke", action="store_true", help="One training step with measurement"
    )
    parser.add_argument(
        "--regression-loss",
        choices=("paired", "all-pairs"),
        default="paired",
        help="pair each prediction with its target (default), or compare all prediction–target pairs in a batch",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    from .registry import DATASET_CONFIG
    from .selection import select_jobs, VARIANTS

    if args.list:
        for kind, items in DATASET_CONFIG.items():
            for name in items:
                print(f"{kind}: {name} [{', '.join(VARIANTS)}]")
        return 0
    try:
        if args.dense_max_parameters < 1:
            raise ValueError("--dense-max-parameters must be positive")
        jobs = select_jobs(DATASET_CONFIG, args.dataset, args.variant)
        if args.profile == "observed" or args.cohort == "complete":
            from .profiles import observed_profiles

            profiles = observed_profiles()
            if args.cohort == "complete":
                jobs = [
                    j
                    for j in jobs
                    if all(v in profiles.get(j[1], {}) for v in VARIANTS)
                ]
            if args.profile == "observed":
                missing = [
                    (name, variant)
                    for _, name, variant in jobs
                    if variant not in profiles.get(name, {})
                ]
                # Explicit selections must never silently lose work. For --dataset all,
                # observed means all available recorded pairs.
                if missing and args.dataset != ["all"]:
                    raise ValueError(f"No observed dimensions for: {missing}")
                jobs = [j for j in jobs if j[2] in profiles.get(j[1], {})]
        if not jobs:
            raise ValueError("Selection contains no jobs")
        for kind, name, variant in jobs:
            print(f"{kind}: {name} / {variant} ({args.profile})")
        if args.dry_run:
            return 0
        if args.data_dir is None or args.output_dir is None:
            raise ValueError("--data-dir and --output-dir are required for training")
        from .experiment import run_jobs

        run_jobs(
            jobs,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            device=args.device,
            smoke=args.smoke,
            profile=args.profile,
            hessian=args.hessian,
            dense_max_parameters=args.dense_max_parameters,
            class_policy=args.class_policy,
            adapt_output=args.adapt_output,
            regression_loss=args.regression_loss,
        )
        return 0
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as error:
        print(f"batch: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
