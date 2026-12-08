"""Verify checkpoint identities, compute ranks, and write the resulting tables atomically."""

from dataclasses import dataclass

import argparse
import csv
import io
import itertools
import math
import os
import re
import shutil
import tempfile

import tomllib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .reader import extract_stream
from .checkpoints import (
    CORPUS,
    MAX_MEMBER,
    VARIANTS,
    _Digest,
    _tasks,
    read_bundle,
    read_archive,
)


def ranks(values, atol, rtols):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("invalid stored spectrum")
    magnitude = float(np.max(np.abs(values)))
    return [
        int(np.count_nonzero(np.abs(values) > atol + rtol * magnitude))
        for rtol in rtols
    ]


def block_audit(matrix, d, m, tolerance):
    if matrix is None:
        return dict(status="matrix_unavailable", off_block_ratio=None, compatible=None)
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (m * (d + 1),) * 2 or not np.isfinite(matrix).all():
        raise ValueError("invalid block matrix")
    # Each row of W belongs to one neuron; biases follow all of W.
    groups = np.concatenate((np.repeat(np.arange(m), d), np.arange(m)))
    scale = float(np.max(np.abs(matrix)))
    if scale == 0:
        return dict(status="zero", off_block_ratio=None, compatible=None)
    scaled = matrix / scale
    ratio = float(
        np.linalg.norm(scaled[groups[:, None] != groups[None, :]])
        / np.linalg.norm(scaled)
    )
    return dict(
        status="assumed_order", off_block_ratio=ratio, compatible=ratio <= tolerance
    )


def _baseline(path):
    rows = {}
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["variant"])
            if key in rows or key[1] not in VARIANTS or int(row["step"]) != 50:
                raise ValueError(f"invalid baseline key: {key}")
            p, fraction = int(row["hessian_dim"]), float(row["active_fraction"])
            if p <= 0 or not math.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError(f"invalid baseline fraction: {key}")
            rank = round(p * fraction)
            if not math.isclose(p * fraction, rank, rel_tol=0, abs_tol=1e-7):
                raise ValueError(
                    f"baseline fraction does not yield integer rank: {key}"
                )
            row["_rank"] = rank
            rows[key] = row
    if not rows:
        raise ValueError("empty baseline")
    return rows


def _index(path, steps):
    result = {}
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if row["time_folder"] != CORPUS or int(row["step"]) not in steps:
                continue
            key = (row["dataset"], row["variant"], int(row["step"]))
            expected = f"results/{CORPUS}/{key[0]}/{key[1]}/{key[2]}-data.pkl"
            if key in result or key[1] not in VARIANTS or row["member"] != expected:
                raise ValueError(f"invalid index key: {key}")
            size = int(row["bytes"])
            crc = row["crc32"].lower()
            if not 0 < size <= MAX_MEMBER or not re.fullmatch("[0-9a-f]{8}", crc):
                raise ValueError(f"invalid index metadata: {key}")
            result[key] = (size, crc)
    return result


def _records(archive, bundles, steps):
    if archive is not None:
        yield from read_archive(archive, steps=steps)
    else:
        for path in bundles:
            yield from read_bundle(path)


def _bool(value):
    return "true" if value else "false"


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _check_baseline(key, old, p, digest, rec, metrics, options):
    if key[2] == 50:
        previous = old.get(key[:2])
        if (
            previous is None
            or int(previous["hessian_dim"]) != p
            or previous["member_sha256"] != digest.sha.hexdigest()
            or previous["member_crc32"].lower() != rec["crc32"]
        ):
            raise ValueError("baseline identity or dimension mismatch")
    values = ranks(metrics.pop("stored_eigenvalues"), options.atol, options.rtols)
    if (
        key[2] == 50
        and values[options.rtols.index(options.primary)] != old[key[:2]]["_rank"]
    ):
        raise ValueError("baseline rank mismatch")

    return values


def _block_policy(metrics, p, d, m, options):
    matrix = metrics.pop("hessian_matrix")
    if p > options.max_dense:
        matrix = None
    if metrics["layer1_role"] != "hidden":
        block = dict(status="not_hidden", off_block_ratio=None, compatible=None)
    elif matrix is None:
        block = dict(status="matrix_unavailable", off_block_ratio=None, compatible=None)
    elif not np.any(matrix):
        block = dict(status="zero", off_block_ratio=None, compatible=None)
    elif options.coordinate_order != "row-major W then b; explicit neuron grouping":
        block = dict(status="unknown_order", off_block_ratio=None, compatible=None)
    else:
        block = block_audit(matrix, d, m, options.tolerance)

    return block


def _read_checked_record(rec, raw, found, expected, old, options):
    key = (rec["dataset"], rec["variant"], rec["step"])
    member = rec.get("member", "")
    try:
        if (
            key in found
            or key[1] not in VARIANTS
            or key[2] not in options.steps
            or member != f"results/{CORPUS}/{key[0]}/{key[1]}/{key[2]}-data.pkl"
            or type(rec["bytes"]) is not int
            or not 0 < rec["bytes"] <= MAX_MEMBER
            or not re.fullmatch("[0-9a-f]{8}", rec["crc32"])
        ):
            raise ValueError("invalid or duplicate record identity")
        if expected is not None and expected.get(key) != (
            rec["bytes"],
            rec["crc32"],
        ):
            raise ValueError("index size or CRC mismatch")

        digest = _Digest(raw, rec["bytes"])
        with io.BufferedReader(digest, buffer_size=65536) as stream:
            metrics = extract_stream(stream, expected_step=key[2], audit=True)
            if (
                stream.read(1)
                or digest.n != rec["bytes"]
                or f"{digest.crc:08x}" != rec["crc32"]
            ):
                raise ValueError("size, CRC or trailing bytes mismatch")

        shapes = metrics["weight_shapes"]
        m, d = shapes[1]
        p = metrics["hessian_dim"]
        values = _check_baseline(key, old, p, digest, rec, metrics, options)
        block = _block_policy(metrics, p, d, m, options)

        return dict(
            rec=rec,
            metrics=metrics,
            p=p,
            d=d,
            m=m,
            sha=digest.sha.hexdigest(),
            ranks=dict(zip(options.rtols, values)),
            block=block,
        )
    except Exception as exc:
        raise ValueError(f"{member or key}: {exc}") from exc


def _validate_selection(found, expected, old, steps):
    if not found:
        raise ValueError("empty selection")
    if expected is not None:
        missing = expected.keys() - found.keys()
        if missing:
            raise ValueError(f"index records missing from input: {sorted(missing)[0]}")
    if 50 in steps and set(old) != {k[:2] for k in found if k[2] == 50}:
        raise ValueError("baseline step-50 key set differs from supplied records")
    for (ds, variant, step), item in found.items():
        other = found.get((ds, variant, 100)) if step == 50 else None
        if other is not None and (
            item["metrics"]["weight_shapes"] != other["metrics"]["weight_shapes"]
            or item["rec"]["task"] != other["rec"]["task"]
        ):
            raise ValueError(
                f"{ds}/{variant}: architecture or task changed between steps 50 and 100: "
                f"{item['metrics']['weight_shapes']} vs {other['metrics']['weight_shapes']}"
            )


def _cohorts(archive_tasks, old, found, expected, steps):
    datasets = sorted(
        set(archive_tasks)
        | {k[0] for k in old}
        | {k[0] for k in found}
        | ({k[0] for k in expected} if expected is not None else set())
    )
    triples = {
        (ds, step)
        for ds in datasets
        for step in steps
        if all((ds, v, step) in found for v in VARIANTS)
    }
    paired = (
        {ds for ds in datasets if all((ds, step) in triples for step in steps)}
        if len(steps) == 2
        else set()
    )
    return datasets, triples, paired


def _census_table(datasets, steps, found, expected, triples, paired):
    census = []
    for ds, v, step in itertools.product(datasets, VARIANTS, steps):
        key = ds, v, step
        status = (
            "present"
            if key in found
            else "not_supplied"
            if expected is not None and key in expected
            else "missing"
        )
        census.append(
            dict(
                dataset=ds,
                variant=v,
                step=step,
                status=status,
                absence_scope="index" if expected is not None else "input_only",
                complete_triple=_bool((ds, step) in triples),
                paired_complete_triple=_bool(ds in paired),
            )
        )
    return census


def _record_tables(found, triples, paired, old, options):
    rank_rows, block_rows = [], []
    for key in sorted(found):
        ds, variant, step = key
        item = found[key]
        rec, metrics = item["rec"], item["metrics"]
        p, d, m = item["p"], item["d"], item["m"]
        other_step = next((s for s in options.steps if s != step), None)
        other = (
            found.get((ds, variant, other_step)) if len(options.steps) == 2 else None
        )

        common = dict(
            dataset=ds,
            variant=variant,
            task=rec["task"],
            step=step,
            member=rec["member"],
            member_sha256=item["sha"],
            member_crc32=rec["crc32"],
            d=d,
            m=m,
            p=p,
            layer1_role=metrics["layer1_role"],
            affine_width_chain=";".join(
                map(
                    str,
                    [
                        metrics["weight_shapes"][0][1],
                        *(w[0] for w in metrics["weight_shapes"]),
                    ],
                )
            ),
            paired_key=_bool(other is not None),
            complete_triple=_bool((ds, step) in triples),
            paired_complete_triple=_bool(ds in paired),
        )
        block_rows.append(
            dict(
                **common,
                matrix_check=metrics["matrix_check"],
                tolerance=options.tolerance,
                coordinate_order=options.coordinate_order,
                provenance="unidentified",
                activation="unknown",
                **item["block"],
            )
        )

        for rtol in options.rtols:
            rank = item["ranks"][rtol]
            comparator = m * min(4, d + 1)
            delta = (
                (item["ranks"][rtol] - other["ranks"][rtol])
                if other is not None
                else None
            )
            baseline_match = (
                _bool(rank == old[key[:2]]["_rank"])
                if step == 50 and rtol == options.primary
                else ""
            )
            rank_rows.append(
                dict(
                    **common,
                    atol=options.atol,
                    rtol=rtol,
                    rank=rank,
                    rank_over_p=rank / p,
                    rank_over_m=rank / m,
                    comparator=comparator,
                    rank_minus_comparator=rank - comparator,
                    baseline_match=baseline_match,
                    paired_step=other_step if other else None,
                    paired_rank_delta=delta,
                )
            )
    return rank_rows, block_rows


def _group_table(rank_rows, steps, rtols):
    # Aggregates use complete triples, plus the same paired-triple intersection at both steps.
    groups = []
    for scope in ("complete_triples", "paired_complete_triples"):
        for step, rtol, variant in itertools.product(steps, rtols, VARIANTS):
            selected = [
                r
                for r in rank_rows
                if r["step"] == step
                and r["rtol"] == rtol
                and r["variant"] == variant
                and r["complete_triple"] == "true"
                and (
                    scope != "paired_complete_triples"
                    or r["paired_complete_triple"] == "true"
                )
            ]
            groups.append(
                dict(
                    scope=scope,
                    step=step,
                    rtol=rtol,
                    variant=variant,
                    count=len(selected),
                    matches=sum(r["rank_minus_comparator"] == 0 for r in selected),
                )
            )
    return groups


def _publish_tables(output, census, rank_rows, block_rows, groups):
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        for name, rows in [
            ("census.csv", census),
            ("rank-audit.csv", rank_rows),
            ("neuron-block-audit.csv", block_rows),
            ("groups.csv", groups),
        ]:
            _write_csv(stage / name, rows, list(rows[0]))
        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
        os.rename(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


@dataclass(frozen=True)
class AuditOptions:
    steps: tuple[int, ...]
    rtols: tuple[float, ...]
    atol: float
    primary: float
    tolerance: float
    max_dense: int
    coordinate_order: str


def _load_options(config):
    with config.open("rb") as f:
        options = tomllib.load(f)["archive"]
    steps = tuple(options["steps"])
    rtols = tuple(options["rank_rtols"])
    atol = float(options["rank_atol"])
    primary = float(options["primary_rtol"])
    tolerance = float(options["block_tolerance"])
    max_dense = int(options["max_dense_params"])

    if (
        not steps
        or len(set(steps)) != len(steps)
        or any(s not in (50, 100) for s in steps)
        or not rtols
        or len(set(rtols)) != len(rtols)
        or primary not in rtols
        or primary != 1e-6
        or atol != 1e-10
        or options["reference_batch"] != 4
        or any(not math.isfinite(x) or x < 0 for x in (*rtols, atol, tolerance))
        or not 0 < max_dense <= 256
    ):
        raise ValueError("invalid audit configuration")

    return AuditOptions(
        steps, rtols, atol, primary, tolerance, max_dense, options["coordinate_order"]
    )


def run_audit(config, output, baseline, *, bundles=(), archive=None, index=None):
    config, output, baseline = Path(config), Path(output), Path(baseline)
    bundles = tuple(Path(p) for p in bundles)
    if (archive is None) == (not bundles):
        raise ValueError("provide exactly one archive or one or more bundles")

    options = _load_options(config)
    steps = options.steps
    old = _baseline(baseline)
    expected = _index(Path(index), steps) if index is not None else None

    archive_tasks = {}
    if archive is not None:
        with ZipFile(archive) as z:
            archive_tasks = _tasks(z)

    found = {}
    for rec, raw in _records(
        Path(archive) if archive is not None else None, bundles, steps
    ):
        key = (rec["dataset"], rec["variant"], rec["step"])
        found[key] = _read_checked_record(rec, raw, found, expected, old, options)

    _validate_selection(found, expected, old, steps)
    datasets, triples, paired = _cohorts(archive_tasks, old, found, expected, steps)
    census = _census_table(datasets, steps, found, expected, triples, paired)
    rank_rows, block_rows = _record_tables(found, triples, paired, old, options)
    groups = _group_table(rank_rows, steps, options.rtols)

    _publish_tables(output, census, rank_rows, block_rows, groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--bundle", type=Path, action="append")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument(
        "--index", type=Path, help="independent ZIP central-directory CSV"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="new output directory"
    )
    args = parser.parse_args()
    run_audit(
        args.config,
        args.output,
        args.baseline,
        archive=args.archive,
        bundles=args.bundle or (),
        index=args.index,
    )


if __name__ == "__main__":
    main()
