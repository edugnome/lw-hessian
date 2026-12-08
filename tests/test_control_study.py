import csv
import io
import json
import os
from pathlib import Path

import pytest

from lw_hesse.controls.protocol import packaged_protocol
from lw_hesse.controls.scores import replay
from lw_hesse.controls.fresh import run_fresh
from lw_hesse.controls.verify import verify_saved, SAVED_CHOICE_SHA

ROOT = (
    Path(os.environ["LW_HESSE_SAVED_ROOT"])
    if os.environ.get("LW_HESSE_SAVED_ROOT")
    else None
)
saved = pytest.mark.skipif(
    ROOT is None, reason="set LW_HESSE_SAVED_ROOT to the saved study inputs"
)


@saved
def test_existing_selection_replays_frozen_choices():
    p = packaged_protocol()
    raw = (ROOT / "data/evidence/width-choice.json").read_bytes()
    choice = json.loads(raw)
    actual = replay(
        p, (ROOT / "results/width-selection.csv").read_bytes(), choice["identity"]
    )
    assert actual == choice
    assert (
        sum(
            1
            for _ in csv.DictReader(
                io.StringIO((ROOT / "results/width-selection.csv").read_text())
            )
        )
        == 60
    )


@saved
def test_saved_control_replay():
    p = packaged_protocol()
    assert verify_saved(p, ROOT) == 144


def test_fresh_small_run_uses_new_choice_hash(tmp_path, monkeypatch):
    from lw_hesse.controls import fresh as study
    from lw_hesse.controls.protocol import sha

    p = packaged_protocol()
    monkeypatch.setattr(
        study,
        "run_search",
        lambda p, out: {
            "choices": {
                "iris": {"narrow": 2, "reference": 4, "wide": 8},
                "diabetes": {"narrow": 2, "reference": 4, "wide": 8},
            }
        },
    )
    seen = []

    def fake_measure(p, choice, digest, out):
        seen.append(digest)

    monkeypatch.setattr(study, "run_measurements", fake_measure)
    run_fresh(p, tmp_path / "new")
    assert seen == [sha((tmp_path / "new/width-choice.json").read_bytes())]
    assert seen[0] != SAVED_CHOICE_SHA
    with pytest.raises(FileExistsError):
        run_fresh(p, tmp_path / "new")


@pytest.mark.parametrize("task", ["iris", "diabetes"])
def test_short_training_probe_and_dense_measurement(task):
    import numpy as np
    import torch
    from lw_hesse.controls.protocol import Protocol
    from lw_hesse.controls.training import train
    from lw_hesse.controls.probes import snapshot, read_probe
    from lw_hesse.controls.measure import measure
    from lw_hesse.hessian.operator import measure_block

    frozen = packaged_protocol()
    p = Protocol(frozen.raw.replace(b"updates = 1000", b"updates = 50"))
    captured = []

    def callback(step, model, data):
        captured.append((step, snapshot(p, task, 4, model, data)))

    score = train(p, task, 4, 11, on_state=callback)
    assert np.isfinite(score) and captured[0][0] == 50
    a = read_probe(captured[0][1], p, task, 4)
    cfg = p.spec["measurement"]
    compact = measure(a["z"][:4], a["weight"], a["bias"], cfg)
    dense = measure_block(
        torch.tensor(a["z"][:4]),
        torch.tensor(a["weight"]),
        torch.tensor(a["bias"]),
        "tanh",
        atol=cfg["rank_atol"],
        rtol=cfg["rank_rtol"],
    )
    assert compact["rank"] == dense.spectral.rank
    np.testing.assert_allclose(
        compact["eigenvalues"],
        dense.spectral.eigenvalues.numpy(),
        atol=3e-13,
        rtol=2e-12,
    )


def test_selection_waves_without_training(tmp_path, monkeypatch):
    from lw_hesse.controls import fresh as study, training

    p = packaged_protocol()
    calls = []

    def score(p, task, width, seed):
        calls.append((task, width, seed))
        return 0.8 if task == "iris" else 0.2

    monkeypatch.setattr(training, "train", score)
    result = study.run_search(p, tmp_path)
    assert result["identity"]["code_sha256"] == study.code_hashes()
    assert calls[:3] == [("diabetes", 4, seed) for seed in (11, 23, 37)]
    assert result["choices"]["iris"]["reference"] == 2
    assert result["choices"]["diabetes"]["reference"] == 2
    assert len(calls) <= 60
    assert (
        replay(p, (tmp_path / "width-selection.csv").read_bytes(), result["identity"])
        == result
    )


def test_one_real_measurement_run(tmp_path, monkeypatch):
    from lw_hesse.controls import fresh as study
    from lw_hesse.controls import tables
    from lw_hesse.controls.protocol import Protocol

    frozen = packaged_protocol()
    p = Protocol(
        frozen.raw.replace(b"updates = 1000", b"updates = 50").replace(
            b"steps = [50, 1000]", b"steps = [50]"
        )
    )
    key = ("iris", "reference", 4, 101)
    monkeypatch.setattr(study, "planned_keys", lambda p, choice: [key])
    monkeypatch.setattr(tables, "planned_keys", lambda p, choice: [key])
    study.run_measurements(p, {}, "a" * 64, tmp_path)
    rows = list(csv.DictReader((tmp_path / "width-controls.csv").open()))
    assert len(rows) == 4
    assert {int(row["B"]) for row in rows} == {1, 2, 4, 8}
    assert all(row["choice_sha256"] == "a" * 64 for row in rows)
    assert (tmp_path / "probes/iris-reference-w4-s101-step50.npz").exists()


@saved
def test_replay_rejects_tampered_saved_table(tmp_path):
    import shutil

    p = packaged_protocol()
    shutil.copytree(
        ROOT / "data/evidence/width-probes", tmp_path / "data/evidence/width-probes"
    )
    shutil.copy2(
        ROOT / "data/evidence/width-choice.json",
        tmp_path / "data/evidence/width-choice.json",
    )
    shutil.copytree(
        ROOT / "results", tmp_path / "results", ignore=shutil.ignore_patterns("*")
    )
    shutil.copy2(
        ROOT / "results/width-selection.csv", tmp_path / "results/width-selection.csv"
    )
    table = (ROOT / "results/width-controls.csv").read_bytes()
    (tmp_path / "results/width-controls.csv").write_bytes(
        table.replace(b"frozen_operator_control", b"bad_operator_control", 1)
    )
    with pytest.raises(ValueError, match="control rows"):
        verify_saved(p, tmp_path)


def test_fresh_code_identity_tracks_executable_implementations(tmp_path, monkeypatch):
    from lw_hesse.controls import (
        fresh,
        identity,
        tables,
        verify,
        measure,
        probes,
        protocol,
        scores,
        selection,
        training,
    )
    from lw_hesse.hessian.operator import measure_block
    from lw_hesse.hessian.spectrum import spectrum

    expected = {
        module.__name__
        for module in (
            fresh,
            identity,
            tables,
            verify,
            measure,
            probes,
            protocol,
            scores,
            selection,
            training,
        )
    } | {measure_block.__module__, spectrum.__module__}
    before = identity.code_hashes()
    assert set(before) == expected
    changed = tmp_path / "training.py"
    changed.write_bytes(Path(training.__file__).read_bytes() + b"\n# identity change\n")
    monkeypatch.setattr(training, "__file__", str(changed))
    after = identity.code_hashes()
    assert after[training.__name__] != before[training.__name__]
    assert {key for key in before if before[key] != after[key]} == {training.__name__}


@saved
def test_saved_and_fresh_run_identities_are_distinct():
    from lw_hesse.controls.identity import code_hashes

    saved_choice = json.loads((ROOT / "data/evidence/width-choice.json").read_bytes())
    saved_hashes = saved_choice["identity"]["code"]
    current = code_hashes()
    assert saved_hashes != current
    assert "width_training" in saved_hashes
    assert "lw_hesse.controls.training" in current


def test_controls_package_exposes_help():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "lw_hesse.controls", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "verify-saved" in result.stdout
    assert "fresh" in result.stdout


def test_compact_rank_excludes_eigenvalue_equal_to_threshold():
    import numpy as np
    from lw_hesse.controls.measure import measure

    z = np.array([[0.0]])
    weights = np.array([[0.0]])
    bias = np.array([0.5])
    settings = dict(rank_atol=0.0, rank_rtol=0.0, input_atol=0.0, input_rtol=0.0)
    baseline = measure(z, weights, bias, settings)
    assert baseline["rank"] == 1
    settings["rank_atol"] = baseline["hessian_spectral_norm"]
    assert measure(z, weights, bias, settings)["rank"] == 0
