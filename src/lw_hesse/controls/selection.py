"""Deterministic selection from complete waves of validation scores only."""

import math
from fractions import Fraction
from numbers import Real

from lw_hesse.controls.protocol import Protocol, prepare_task


def _configuration(p: Protocol, task: str):
    spec = p.spec
    try:
        t = spec["tasks"][task]
        selection = spec["selection"]
        coarse = selection["widths"]
        extensions = selection["extensions"]
        seeds = spec["search_seeds"]
        metric, tolerance = t["metric"], t["tolerance"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{task}: missing selection configuration") from exc
    if (
        not isinstance(coarse, list)
        or len(coarse) < 2
        or any(type(w) is not int or w < 1 for w in coarse)
        or coarse != sorted(set(coarse))
        or not isinstance(extensions, list)
        or len(extensions) != 2
        or any(type(w) is not int or w < 1 for w in extensions)
        or not extensions[0] < coarse[0] < coarse[-1] < extensions[1]
        or selection.get("max_extensions") != 1
        or selection.get("max_midpoints") != 2
        or not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(f"{task}: invalid selection configuration")
    if metric == "accuracy" and tolerance == "1/n_val":
        n_val = len(prepare_task(p, task).ids[1])
        if n_val < 1:
            raise ValueError(f"{task}: empty validation set")
        tol = Fraction(1, n_val)
    elif (
        metric == "r2_original_scale"
        and isinstance(tolerance, (int, float))
        and not isinstance(tolerance, bool)
        and math.isfinite(tolerance)
        and tolerance >= 0
    ):
        n_val = None
        tol = Fraction(str(tolerance))
    else:
        raise ValueError(f"{task}: invalid metric or tolerance")
    return coarse, extensions, seeds, n_val, tol


def _geometric_midpoint(a: int, b: int) -> int:
    product = a * b
    lower = math.isqrt(product)
    return lower + (4 * product >= (2 * lower + 1) ** 2)


def _score_values(task, scores, seeds, n_val):
    if not isinstance(scores, dict):
        raise ValueError(f"{task}: scores must be a dict")
    values = {}
    for key, score in scores.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or any(type(part) is not int for part in key)
            or key[0] < 1
            or key[1] not in seeds
        ):
            raise ValueError(f"{task}: invalid score key {key!r}")
        if (
            isinstance(score, bool)
            or not isinstance(score, Real)
            or score > 1
            or not math.isfinite(score)
        ):
            raise ValueError(f"{task}: invalid score at {key!r}")
        if n_val is not None:
            correct = round(score * n_val)
            if not 0 <= correct <= n_val or abs(score - correct / n_val) > 2 * math.ulp(
                float(score)
            ):
                raise ValueError(f"{task}: invalid accuracy at {key!r}")
            value = Fraction(correct, n_val)
        else:
            value = Fraction(str(float(score)))
        values[key] = value

    observed = {width for width, _ in values}
    for width in observed:
        for seed in seeds:
            if (width, seed) not in values:
                raise ValueError(f"{task}: missing score at {(width, seed)!r}")

    return values, observed


def _peak(widths, values, seeds):
    means = {
        width: sum((values[width, seed] for seed in seeds), Fraction()) / len(seeds)
        for width in widths
    }
    return min(widths, key=lambda width: (-means[width], width)), means


def _evaluate(p: Protocol, task: str, scores: dict):
    coarse, extensions, seeds, n_val, tolerance = _configuration(p, task)
    values, observed = _score_values(task, scores, seeds, n_val)

    coarse_set = set(coarse)
    if not observed:
        return "coarse", list(coarse), None
    if not coarse_set <= observed:
        raise ValueError(f"{task}: incomplete coarse wave")

    best, _ = _peak(coarse, values, seeds)
    edge = (
        [extensions[0]]
        if best == coarse[0]
        else [extensions[1]]
        if best == coarse[-1]
        else []
    )
    after_edge = coarse_set | set(edge)
    if observed == coarse_set and edge:
        return "edge", edge, None
    if not after_edge <= observed:
        raise ValueError(f"{task}: incomplete edge wave or unexpected widths")

    checked = sorted(after_edge)
    best, _ = _peak(checked, values, seeds)
    index = checked.index(best)
    neighbours = checked[max(0, index - 1) : index] + checked[index + 1 : index + 2]
    midpoints = sorted({_geometric_midpoint(best, w) for w in neighbours} - after_edge)
    final = after_edge | set(midpoints)
    if observed == after_edge and midpoints:
        return "midpoint", midpoints, None
    if observed != final:
        raise ValueError(
            f"{task}: incomplete midpoint wave or unexpected widths: {sorted(observed ^ final)}"
        )

    return "complete", [], _width_decision(final, values, seeds, tolerance)


def _width_decision(final, values, seeds, tolerance):
    best, means = _peak(sorted(final), values, seeds)
    reference = min(w for w in final if means[best] - means[w] <= tolerance)
    result = {
        "narrow": max(1, (reference + 1) // 2),
        "reference": reference,
        "wide": 2 * reference,
        "best_width": best,
        "best_mean": float(means[best]),
        "tolerance": float(tolerance),
        "cutoff": float(means[best] - tolerance),
        "tested_widths": sorted(final),
        "neighbour_tested": {
            "narrow": max(1, (reference + 1) // 2) in final,
            "wide": 2 * reference in final,
        },
        "range": [min(final), max(final)],
        "score_range": [float(min(means.values())), float(max(means.values()))],
    }
    return result


def next_stage(
    p: Protocol, task: str, scores: dict[tuple[int, int], float]
) -> tuple[str, list[int]]:
    """Return the next entire wave; reject partial or out-of-protocol snapshots."""
    stage, widths, _ = _evaluate(p, task, scores)
    return stage, widths


def decision(p: Protocol, task: str, scores: dict[tuple[int, int], float]) -> dict:
    """Return the selection only after every required wave has completed."""
    stage, _, result = _evaluate(p, task, scores)
    if stage != "complete":
        raise ValueError(f"{task}: selection incomplete; next stage is {stage}")
    return result
