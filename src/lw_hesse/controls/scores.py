"""Select layer widths from validation scores."""

import csv
import io
import json
import math

from .protocol import sha

FIELDS = (
    "task",
    "stage",
    "width",
    "seed",
    "metric",
    "validation_score",
    "identity_sha256",
)


def canonical(obj):
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        + "\n"
    ).encode()


def replay(p, scores_csv, ident):
    """Rebuild the choice from validation rows alone; never load probes/test/spectra."""
    from .selection import next_stage, decision

    reader = csv.DictReader(io.StringIO(scores_csv.decode()))
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("score table schema")
    rows = list(reader)
    tasks = p.spec["tasks"]
    ctx = sha(canonical(ident))
    picked = {}
    if {r["task"] for r in rows} != set(tasks):
        raise ValueError("incomplete tasks")
    for task in sorted(tasks):
        observed = {}
        for r in rows:
            if r["task"] != task:
                continue
            k = (int(r["width"]), int(r["seed"]))
            value = float(r["validation_score"])
            if (
                r["metric"] != tasks[task]["metric"]
                or r["identity_sha256"] != ctx
                or k in observed
                or not math.isfinite(value)
            ):
                raise ValueError(f"invalid score identity: {task}/{k}")
            observed[k] = (r["stage"], value)
        used = {}
        while True:
            stage, widths = next_stage(p, task, used)
            if stage == "complete":
                break
            for w in widths:
                for s in p.spec["search_seeds"]:
                    if (w, s) not in observed or observed[w, s][0] != stage:
                        raise ValueError(f"missing stage score: {task}/{stage}/{w}/{s}")
                    used[w, s] = observed[w, s][1]
        if used.keys() != observed.keys():
            raise ValueError("unexpected score rows")
        picked[task] = decision(p, task, used)
    return dict(identity=ident, scores_sha256=sha(scores_csv), choices=picked)
