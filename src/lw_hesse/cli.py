"""Train MLPs, compare saved spectra, or measure a fixed layer."""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

STUDIES = {
    "batch": (".batch.__main__", "train MLPs across datasets and model sizes"),
    "archive": (".archive.cli", "analyze archived states or rank tables"),
    "controls": (".controls.cli", "run or verify the Iris and Diabetes control study"),
}


def _read(path):
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError("input JSON must be an object")
    return result


def _write(path, result):
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _parser():
    parser = argparse.ArgumentParser(prog="lw-hesse", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, (_, description) in STUDIES.items():
        sub.add_parser(name, help=description)

    _add_batch_reports(sub)
    _add_measurements(sub)
    return parser


def _add_batch_reports(sub):
    inputs = sub.add_parser(
        "check-inputs", help="check dataset schemas and class labels before training"
    )
    inputs.add_argument("--data-dir", type=Path, required=True)
    inputs.add_argument("--output", type=Path, required=True)

    summary = sub.add_parser(
        "batch-summary", help="compare second hidden layers in a new training run"
    )
    summary.add_argument("--run", type=Path, required=True)
    summary.add_argument("--step", type=int, default=50)
    summary.add_argument("--atol", type=float, default=1e-10)
    summary.add_argument("--rtol", type=float, default=1e-6)
    summary.add_argument("--output", type=Path, required=True)


def _add_measurements(sub):
    checks = sub.add_parser(
        "operator-checks", help="write deterministic synthetic operator controls"
    )
    checks.add_argument("--output", type=Path, required=True, help="output CSV path")

    rank = sub.add_parser(
        "spectrum-rank", help="rank a supplied signed eigenvalue spectrum"
    )
    rank.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSON object with eigenvalues and width",
    )
    rank.add_argument("--output", type=Path, required=True, help="output JSON path")
    rank.add_argument("--atol", type=float, default=1e-10)
    rank.add_argument("--rtol", type=float, default=1e-6)

    block = sub.add_parser(
        "measure-block", help="measure a supplied tanh block and frozen ReLU control"
    )
    block.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSON object with z, weight and bias arrays",
    )
    block.add_argument("--output", type=Path, required=True, help="output JSON path")
    block.add_argument("--rank-atol", type=float, default=1e-10)
    block.add_argument("--rank-rtol", type=float, default=1e-6)
    block.add_argument("--input-atol", type=float, default=1e-12)
    block.add_argument("--input-rtol", type=float, default=1e-10)


def _calculate_report(args):
    if args.action == "batch-summary":
        from .batch.summary import summarize_run

        return summarize_run(args.run, args.step, args.atol, args.rtol)

    data = _read(args.input)
    if args.action == "spectrum-rank":
        from .hessian.rank import spectrum_rank

        return spectrum_rank(
            data["eigenvalues"], data["width"], atol=args.atol, rtol=args.rtol
        )

    from .controls.measure import measure

    keys = ("rank_atol", "rank_rtol", "input_atol", "input_rtol")
    tolerances = {key: getattr(args, key) for key in keys}
    return measure(data["z"], data["weight"], data["bias"], tolerances)


def _run_command(args):
    if args.action == "check-inputs":
        from .batch.inputs import check_inputs

        result = check_inputs(args.data_dir)
        _write(args.output, result)
        return int(any(row["status"] != "ok" for row in result.values()))

    if args.action == "operator-checks":
        from .hessian.checks import write_checks

        write_checks(args.output)
        return 0

    _write(args.output, _calculate_report(args))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in STUDIES:
        module, _ = STUDIES[argv[0]]
        return import_module(module, __package__).main(argv[1:])

    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _run_command(args)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
