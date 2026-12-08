"""Commands for checkpoint inventory, rank comparisons and precision checks."""

import argparse
import json
from contextlib import nullcontext
from importlib import resources
from pathlib import Path
from zipfile import ZipFile

from .study import inventory, precision_summary, read_csv, summarize, write_csv


def _parser():
    parser = argparse.ArgumentParser(prog="lw-hesse archive", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    _report_commands(sub)
    _record_commands(sub)
    _measurement_commands(sub)
    return parser


def _report_commands(sub):

    p = sub.add_parser("summary", help="summarize a long-form rank audit")
    p.add_argument("--audit", required=True, type=Path)
    p.add_argument("--census", type=Path)
    p.add_argument("--rtol", type=float, default=1e-6)
    p.add_argument("--precision", type=Path, action="append", default=[])

    p = sub.add_parser("inventory", help="inventory an exported step-50 checkpoint CSV")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)


def _record_commands(sub):
    p = sub.add_parser("coverage", help="inventory the measurement ZIP")
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)

    p = sub.add_parser("pack", help="prepare a private bundle of existing records")
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--steps", type=int, nargs="+", choices=(50, 100), default=[50, 100])

    p = sub.add_parser(
        "export", help="extract step-50 baseline without executing pickle"
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--bundle", type=Path)
    p.add_argument("--output", required=True, type=Path)


def _measurement_commands(sub):
    p = sub.add_parser("audit", help="recompute rank tables from archive or bundles")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--bundle", type=Path, action="append")
    p.add_argument("--config", type=Path, help="override the packaged protocol")
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--index", type=Path)
    p.add_argument("--output", required=True, type=Path)

    p = sub.add_parser("precision", help="recompute matrix precision from bundles")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--bundle", required=True, action="append", type=Path)
    p.add_argument("--kind", choices=("small", "large", "symmetric"), required=True)
    p.add_argument("--output", required=True, type=Path)


def _summary(args):
    observations = read_csv(args.audit)
    census = read_csv(args.census) if args.census else None
    result = summarize(observations, rtol=args.rtol, census=census)

    result["precision"] = {
        str(path): precision_summary(read_csv(path)) for path in args.precision
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


def _records(args):
    from . import checkpoints

    if args.action == "coverage":
        with ZipFile(args.archive) as archive:
            write_csv(args.output, checkpoints.archive_coverage(archive))
    elif args.action == "pack":
        with args.output.open("xb") as output:
            checkpoints.pack_selection(args.archive, output, steps=args.steps)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)

        records = (
            checkpoints.read_archive(args.archive)
            if args.archive
            else checkpoints.read_bundle(args.bundle)
        )
        checkpoints.export_rows(records, args.output)


def _config(override=None):
    if override is not None:
        return nullcontext(override)

    resource = resources.files("lw_hesse").joinpath("config", "width-study.toml")
    return resources.as_file(resource)


def _audit(args):
    from .audit import run_audit

    with _config(args.config) as config:
        run_audit(
            config,
            args.output,
            args.baseline,
            archive=args.archive,
            bundles=args.bundle or (),
            index=args.index,
        )


def _precision(args):
    if args.kind == "small":
        from .precision import run

        with _config() as config:
            write_csv(args.output, run(args.root, args.bundle, config=config))
    else:
        from .block_precision import run, publish

        rows = run(args.root, args.bundle, symmetric_part=args.kind == "symmetric")
        publish(args.output, rows)


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.action == "summary":
        _summary(args)
    elif args.action == "inventory":
        write_csv(args.output, inventory(read_csv(args.input)))
    elif args.action in {"coverage", "pack", "export"}:
        _records(args)
    elif args.action == "audit":
        _audit(args)
    else:
        _precision(args)


if __name__ == "__main__":
    main()
