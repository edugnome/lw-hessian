"""Compare second hidden layers at one step in newly trained MLPs."""

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from ..hessian.rank import spectrum_rank

VARIANTS = ("no", "sure", "huge")


def observation(path, step, atol, rtol):
    with path.open(encoding="utf8") as f:
        state = json.load(f)
    if state["iteration"] != step or "layer.2" not in state:
        raise ValueError(f"wrong step or no second hidden layer: {path}")
    layer = state["layer.1"]
    weights = layer["weights"]
    m, d = len(weights), len(weights[0]) if weights else 0
    p = m * (d + 1)
    block = layer["hessian_compact"]
    if (
        not d
        or any(len(row) != d for row in weights)
        or len(layer["bias"]) != m
        or block["parameter_count"] != p
    ):
        raise ValueError(f"inconsistent layer dimensions: {path}")
    status = block["status"]
    if status == "structural_zero" and block["rank"] == 0:
        rank = 0
    elif status == "undefined_at_kink" and block["rank"] is None:
        rank = None
    elif status == "computed" and len(block["eigenvalues"]) == p:
        rank = spectrum_rank(block["eigenvalues"], m, atol=atol, rtol=rtol)["rank"]
    else:
        raise ValueError(f"unsupported or inconsistent measurement: {path}")
    return dict(
        status=status,
        d=d,
        m=m,
        p=p,
        rank=rank,
        rank_over_p=None if rank is None else rank / p,
        rank_over_m=None if rank is None else rank / m,
        profile=state["methodology"]["profile"],
    )


def summarize_run(folder, step=50, atol=1e-10, rtol=1e-6):
    import math

    if step < 1 or not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError(
            "expected a positive step and finite nonnegative rank tolerances"
        )
    datasets = _read_run(folder, step, atol, rtol)
    if not datasets:
        raise ValueError("no dataset/variant run directories found")
    complete = [
        name
        for name, models in datasets.items()
        if all(m["rank"] is not None for m in models.values())
    ]
    comparisons = _compare_complete(datasets, complete)
    return dict(
        source="new_training",
        step=step,
        atol=atol,
        rtol=rtol,
        complete_triples=len(complete),
        complete_datasets=complete,
        comparisons=comparisons,
        datasets=datasets,
    )


def _read_run(folder, step, atol, rtol):
    """Read model directories in stable dataset and variant order."""
    datasets = {}
    for dataset in sorted(Path(folder).iterdir()):
        if not dataset.is_dir() or not any((dataset / v).is_dir() for v in VARIANTS):
            continue
        models = {}
        for variant in VARIANTS:
            run = dataset / variant
            path = run / f"{step}-data.json"
            if path.is_file():
                models[variant] = observation(path, step, atol, rtol)
            else:
                models[variant] = {
                    "status": "no_checkpoint" if run.is_dir() else "no_model_directory",
                    "rank": None,
                }
        datasets[dataset.name] = models
    return datasets


def _compare_complete(datasets, complete):
    """Compare exact rank ratios over the common complete triples."""
    comparisons = {}
    for left, right in zip(VARIANTS, VARIANTS[1:]):
        results = {}
        for field, denom in [
            ("rank", None),
            ("rank_over_p", "p"),
            ("rank_over_m", "m"),
        ]:
            counts = Counter()
            for name in complete:
                a, b = (datasets[name][v] for v in (left, right))
                x, y = (Fraction(s["rank"], s[denom] if denom else 1) for s in (a, b))
                counts["higher" if y > x else "lower" if y < x else "equal"] += 1
            results[field] = {key: counts[key] for key in ("lower", "equal", "higher")}
        comparisons[f"{left}_vs_{right}"] = results
    return comparisons
