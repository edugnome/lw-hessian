"""Replay saved choices and compare each block spectrum with a dense Hessian."""

import csv
import io
import json

from .protocol import sha
from .scores import canonical, replay
from .tables import CHOICE_SHA as SAVED_CHOICE_SHA, replay_files


def _dense_registry(root, rows):
    folder = root / "data/evidence/width-probes"
    with (folder / "manifest.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))

    if {path.name for path in folder.glob("*.npz")} != {r["file"] for r in records}:
        raise ValueError("missing or unexpected probe files")
    indexed = {
        (r["task"], r["role"], int(r["width"]), int(r["seed"]), int(r["step"])): r
        for r in records
    }
    expected_rows = {
        (
            r["task"],
            r["role"],
            int(r["width"]),
            int(r["seed"]),
            int(r["step"]),
            int(r["B"]),
        ): r
        for r in rows
    }
    if len(indexed) != len(records) or len(expected_rows) != len(rows):
        raise ValueError("duplicate control keys")
    return folder, indexed, expected_rows


def _verify_dense_state(p, folder, key, record, expected_rows, cfg):
    import numpy as np
    import torch

    from ..hessian.operator import measure_block
    from .probes import read_probe

    task, role, width, seed, step = key
    a = read_probe((folder / record["file"]).read_bytes(), p, task, width)
    for batch in cfg["batches"]:
        row = expected_rows[(*key, batch)]
        z, w, b = (
            torch.tensor(a[name], dtype=torch.float64)
            for name in ("z", "weight", "bias")
        )
        z = z[:batch]
        dense = measure_block(
            z, w, b, "tanh", atol=cfg["rank_atol"], rtol=cfg["rank_rtol"]
        )
        eig = dense.spectral.eigenvalues.detach().numpy()
        np.testing.assert_allclose(
            json.loads(row["eigenvalues"]), eig, atol=3e-13, rtol=2e-12
        )

        u = torch.column_stack((z, torch.ones(batch, dtype=torch.float64)))
        sv = torch.linalg.svdvals(u).numpy()
        np.testing.assert_allclose(
            json.loads(row["singular_values"]), sv, atol=2e-13, rtol=2e-12
        )
        rank_u = int(
            np.count_nonzero(sv > cfg["input_atol"] + cfg["input_rtol"] * sv.max())
        )

        if (
            dense.spectral.rank != int(row["rank"])
            or rank_u != int(row["rank_u"])
            or len(b) * rank_u != int(row["m_rank_u"])
        ):
            raise ValueError("dense control rank mismatch")

        _verify_relu(z, w, b, row)


def _verify_relu(z, w, b, row):
    from ..hessian.operator import measure_block

    try:
        relu = measure_block(z, w, b, "relu")
    except ValueError as exc:
        if "nondifferentiable" not in str(exc):
            raise
        if row["relu_status"] != "nonsmooth" or row["relu_rank"] != "":
            raise ValueError("ReLU kink status mismatch") from exc
    else:
        if (
            relu.spectral.rank != 0
            or row["relu_status"] != "zero"
            or row["relu_rank"] != "0"
        ):
            raise ValueError("ReLU control rank mismatch")


def _dense_verify(p, root, rows):
    """Independently check all saved ranks and spectra with dense autograd."""
    import torch

    folder, indexed, expected_rows = _dense_registry(root, rows)
    cfg = p.spec["measurement"]
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for key, record in indexed.items():
            _verify_dense_state(p, folder, key, record, expected_rows, cfg)
    finally:
        torch.set_num_threads(previous_threads)


def verify_saved(p, root):
    """Recompute the selected widths and spectra from saved observations."""
    raw = (root / "data/evidence/width-choice.json").read_bytes()
    if sha(raw) != SAVED_CHOICE_SHA:
        raise ValueError("saved choice hash mismatch")
    choice = json.loads(raw)
    identity = choice["identity"]
    if identity["config_sha256"] != sha(p.raw):
        raise ValueError("saved configuration mismatch")

    scores = (root / "results/width-selection.csv").read_bytes()
    if canonical(replay(p, scores, identity)) != raw:
        raise ValueError("saved selection mismatch")

    actual = replay_files(p, choice, root, sha(raw))
    expected = (root / "results/width-controls.csv").read_bytes()
    if actual != expected:
        raise ValueError("saved control rows do not match recalculation")

    rows = list(csv.DictReader(io.StringIO(actual.decode())))
    if len(rows) != 144:
        raise ValueError("saved control count mismatch")
    _dense_verify(p, root, rows)
    return len(rows)
