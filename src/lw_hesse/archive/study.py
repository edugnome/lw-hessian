"""Compare ranks across steps, datasets and model widths."""

import csv
import math
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

VARIANTS = ("no", "sure", "huge")


def read_csv(path):
    with Path(path).open(encoding="utf8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    if not rows:
        raise ValueError("empty output")
    with Path(path).open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _validated_observations(rows, rtol, census):
    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("invalid tolerance")

    keyed = {}
    atols = set()
    for row in rows:
        try:
            tol = float(row["rtol"])
            if not math.isfinite(tol) or tol < 0:
                raise ValueError("invalid tolerance")
            if tol != rtol:
                continue
            atol = float(row["atol"])
            if not math.isfinite(atol) or atol < 0:
                raise ValueError("invalid atol")
            atols.add(atol)

            ds, variant, step = row["dataset"], row["variant"], int(row["step"])
            d, m, p, rank = (int(row[x]) for x in ("d", "m", "p", "rank"))
            key = ds, variant, step
            if key in keyed:
                raise ValueError(f"duplicate observation: {key}")
            if (
                not ds
                or variant not in VARIANTS
                or step not in (50, 100)
                or min(d, m) <= 0
                or p != m * (d + 1)
                or not 0 <= rank <= p
                or int(row["comparator"]) != m * min(4, d + 1)
                or row["task"] not in ("classification", "regression", "unknown")
            ):
                raise ValueError(f"invalid observation: {key}")
            keyed[key] = row
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"invalid audit row: {exc}") from exc

    if not keyed:
        raise ValueError("no observations at requested tolerance")
    if len(atols) != 1:
        raise ValueError("inconsistent atol")

    universe = {key[0] for key in keyed}
    if census is not None:
        universe.update(_census_datasets(census, keyed))
    return keyed, universe, next(iter(atols))


def _census_datasets(census, keyed):
    seen = set()
    present = set()
    for row in census:
        key = (row["dataset"], row["variant"], int(row["step"]))
        if (
            key in seen
            or key[1] not in VARIANTS
            or key[2] not in (50, 100)
            or row["status"] not in ("present", "missing", "not_supplied")
        ):
            raise ValueError(f"invalid census: {key}")
        seen.add(key)
        if row["status"] == "present":
            present.add(key)
    if present != set(keyed):
        raise ValueError("census and audit membership differ")
    return {key[0] for key in seen}


def _cohorts(keyed, universe):
    complete = {
        step: {ds for ds in universe if all((ds, v, step) in keyed for v in VARIANTS)}
        for step in (50, 100)
    }
    paired = complete[50] & complete[100]
    return complete, paired


def _paired_counts(keyed, models):
    changes = {"higher": 0, "equal": 0, "lower": 0}
    matches = {"50": 0, "100": 0}
    changed = []

    for dataset, variant in sorted(models):
        earlier, later = (keyed[dataset, variant, step] for step in (50, 100))
        if any(earlier[x] != later[x] for x in ("d", "m", "p", "task")):
            raise ValueError(f"inconsistent paired observation: {dataset}/{variant}")

        old, new = int(earlier["rank"]), int(later["rank"])
        matches["50"] += old == int(earlier["comparator"])
        matches["100"] += new == int(later["comparator"])
        direction = "higher" if new > old else "lower" if new < old else "equal"
        changes[direction] += 1

        if old != new:
            changed.append(
                dict(
                    dataset=dataset,
                    variant=variant,
                    task=earlier["task"],
                    rank_50=old,
                    rank_100=new,
                )
            )

    return dict(
        count=len(models),
        rank_changes=changes,
        changed=changed,
        comparator_matches=matches,
    )


def _step_pair_comparisons(keyed, paired):
    common = {(ds, v) for ds, v, step in keyed if step == 50 and (ds, v, 100) in keyed}
    complete_pairs = set(product(paired, VARIANTS))

    complete_counts = _paired_counts(keyed, complete_pairs)
    return {
        "common_models": _paired_counts(keyed, common),
        "paired_complete_comparator_matches": complete_counts["comparator_matches"],
        "paired_rank_changes": complete_counts["rank_changes"],
    }


def _variant_comparisons(step, keyed, complete):
    result = {}
    for left, right in (("no", "sure"), ("sure", "huge")):
        comparisons = {
            field: {"higher": 0, "equal": 0, "lower": 0}
            for field in ("rank", "rank_over_p", "rank_over_m")
        }
        details = []
        for ds in sorted(complete[step]):
            a, b = keyed[ds, left, step], keyed[ds, right, step]
            if a["task"] != b["task"]:
                raise ValueError(f"conflicting tasks: {ds}")
            record = {"dataset": ds, "task": a["task"]}
            for field, denominator in (
                ("rank", None),
                ("rank_over_p", "p"),
                ("rank_over_m", "m"),
            ):
                x = Fraction(int(a["rank"]), int(a[denominator]) if denominator else 1)
                y = Fraction(int(b["rank"]), int(b[denominator]) if denominator else 1)
                direction = "higher" if y > x else "lower" if y < x else "equal"
                comparisons[field][direction] += 1
                record[field] = {
                    "left": str(x),
                    "right": str(y),
                    "direction": direction,
                }
            details.append(record)
        comparisons["datasets"] = details
        result[f"{left}_vs_{right}"] = comparisons
    return result


def _step_report(step, keyed, universe, complete):
    states = [r for k, r in keyed.items() if k[2] == step]
    matches = [r for r in states if int(r["rank"]) == int(r["comparator"])]
    excluded = sorted(universe - complete[step])
    item = {
        "records": len(states),
        "complete_triples": len(complete[step]),
        "complete_triple_records": 3 * len(complete[step]),
        "comparator_matches": len(matches),
        "complete_comparator_matches": sum(
            int(r["rank"]) == int(r["comparator"]) and r["dataset"] in complete[step]
            for r in states
        ),
        "comparator_mismatches": [
            dict(
                dataset=r["dataset"],
                variant=r["variant"],
                task=r["task"],
                rank=int(r["rank"]),
                comparator=int(r["comparator"]),
            )
            for r in states
            if int(r["rank"]) != int(r["comparator"])
        ],
        "excluded_from_triples": excluded,
        "missing_variants": {
            ds: [v for v in VARIANTS if (ds, v, step) not in keyed] for ds in excluded
        },
        "task_counts": dict(sorted(Counter(r["task"] for r in states).items())),
        "comparisons": {},
    }
    item["comparisons"] = _variant_comparisons(step, keyed, complete)
    return item


def summarize(rows, *, rtol=1e-6, census=None):
    """Summarize exact rational comparisons for each step and task.

    Observations are dataset/variant/step, not replicates. Comparisons use
    complete triples only and include their per-dataset values.
    """
    keyed, universe, atol = _validated_observations(rows, rtol, census)
    complete, paired = _cohorts(keyed, universe)
    result = {
        "rtol": rtol,
        "atol": atol,
        "paired_complete_triples": len(paired),
        "paired_datasets": sorted(paired),
        "steps": {},
    }
    result.update(_step_pair_comparisons(keyed, paired))
    for step in (50, 100):
        result["steps"][str(step)] = _step_report(step, keyed, universe, complete)
    return result


def inventory(rows):
    result, seen = [], set()
    for row in rows:
        key = row["dataset"], row["variant"], row["step"]
        if key in seen or key[1] not in VARIANTS:
            raise ValueError(f"invalid inventory key: {key}")
        seen.add(key)
        widths = [
            int(row["input_width"]),
            *map(int, row["hidden_widths"].split(";")),
            int(row["output_width"]),
        ]
        if (
            min(widths) <= 0
            or len(widths) < 4
            or int(row["hessian_dim"]) != (widths[1] + 1) * widths[2]
            or row["layer1_role"] != "hidden"
        ):
            raise ValueError(f"invalid dimensions: {key}")
        result.append(
            dict(
                dataset=key[0],
                variant=key[1],
                task=row["task"],
                step=key[2],
                input_width=widths[0],
                hidden_widths=row["hidden_widths"],
                output_width=widths[-1],
                affine_depth=len(widths) - 1,
                total_affine_parameters=sum(
                    (a + 1) * b for a, b in zip(widths, widths[1:])
                ),
                layer1_role=row["layer1_role"],
                matrix_check=row["matrix_check"],
                member_sha256=row["member_sha256"],
            )
        )
    return result


def precision_summary(rows):
    groups = {}
    seen = set()
    for row in rows:
        key = row["dataset"], row["variant"], row["step"], float(row["rtol"])
        if key in seen:
            raise ValueError(f"duplicate precision row: {key}")
        seen.add(key)
        group = groups.setdefault(
            f"{key[2]}/{key[3]:g}", {"total": 0, "covered": 0, "disagreements": 0}
        )
        group["total"] += 1
        if row["recomputed_rank"] != "":
            group["covered"] += 1
            group["disagreements"] += int(
                int(row["stored_rank"]) != int(row["recomputed_rank"])
            )
    return groups
