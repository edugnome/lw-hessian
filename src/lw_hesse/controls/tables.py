"""Compact control-series evidence: no trainer required for replay."""

import csv
import io
import json

from .protocol import sha

# SHA-256 of width-choice.json for the saved control series.
CHOICE_SHA = "2f3b1278a6718883011e2786d1f38b7b58c5affb093144ac2e06561fca149d8f"


def planned_keys(p, choice):
    return [
        (task, role, choice["choices"][task][role], seed)
        for task in sorted(p.spec["tasks"])
        for role in ("narrow", "reference", "wide")
        for seed in p.spec["measure_seeds"]
    ]


def csv_bytes(rows):
    if not rows:
        raise ValueError("empty series")
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode()


def _measure_state(p, key, raw, choice_sha256):
    from .measure import measure
    from .probes import read_probe

    cfg = p.spec["measurement"]
    rows = []
    task, role, width, seed, step = key
    probe = read_probe(raw, p, task, width)
    path = f"{task}-{role}-w{width}-s{seed}-step{step}.npz"
    digest = sha(raw)
    common = dict(
        task=task,
        role=role,
        width=width,
        seed=seed,
        step=step,
        timing="post_update",
        activation="tanh",
        aggregator="sum",
        dtype="float64",
        choice_sha256=choice_sha256,
        probe_sha256=digest,
    )
    manifest_row = dict(
        **common,
        file=path,
        source="prospective",
        layer="second_hidden",
        train_dtype="float32",
        probe_ids=";".join(map(str, probe["row_ids"])),
    )
    for batch in cfg["batches"]:
        metrics = measure(probe["z"][:batch], probe["weight"], probe["bias"], cfg)
        for field in ("singular_values", "eigenvalues"):
            metrics[field] = json.dumps(
                list(metrics[field]), allow_nan=False, separators=(",", ":")
            )
        rows.append(
            dict(
                **common,
                B=batch,
                primary=(batch == cfg["primary_batch"] and step == cfg["primary_step"]),
                relu_kind="frozen_operator_control",
                **metrics,
            )
        )
    return path, manifest_row, rows


def build(p, choice, states, choice_sha256):
    """Generate manifest and control CSV solely from previously saved numeric inputs."""
    cfg = p.spec["measurement"]
    wanted = [(*k, step) for k in planned_keys(p, choice) for step in cfg["steps"]]
    if set(states) != set(wanted):
        raise ValueError("missing or unexpected control states")
    manifest = []
    rows = []
    files = {}
    for key in wanted:
        path, manifest_row, state_rows = _measure_state(
            p, key, states[key], choice_sha256
        )
        manifest.append(manifest_row)
        files[path] = states[key]
        rows.extend(state_rows)
    return files, csv_bytes(manifest), csv_bytes(rows)


def replay_files(p, choice, root, choice_sha256):
    folder = root / "data/evidence/width-probes"
    mf = (folder / "manifest.csv").read_bytes()
    records = list(csv.DictReader(io.StringIO(mf.decode())))
    states = {}
    expected = {
        (*k, s) for k in planned_keys(p, choice) for s in p.spec["measurement"]["steps"]
    }
    for r in records:
        k = r["task"], r["role"], int(r["width"]), int(r["seed"]), int(r["step"])
        if (
            k not in expected
            or k in states
            or r["file"] != "%s-%s-w%d-s%d-step%d.npz" % k
        ):
            raise ValueError("probe manifest key or path mismatch")
        raw = (folder / r["file"]).read_bytes()
        if sha(raw) != r["probe_sha256"]:
            raise ValueError("probe digest mismatch")
        states[k] = raw
    _, new_mf, table = build(p, choice, states, choice_sha256)
    if mf != new_mf:
        raise ValueError("manifest metadata mismatch")
    return table
