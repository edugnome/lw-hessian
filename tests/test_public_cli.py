"""Behavioural tests for the public command line and measurement API."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from lw_hesse.hessian.operator import measure_block
from lw_hesse.controls.measure import measure


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "lw_hesse", *map(str, args)],
        capture_output=True,
        text=True,
    )


def test_spectrum_rank_and_normalizations(tmp_path):
    source, out = tmp_path / "spectrum.json", tmp_path / "rank.json"
    source.write_text(json.dumps({"eigenvalues": [-2, 0, 1e-7, 1], "width": 2}))
    result = cli("spectrum-rank", "--input", source, "--output", out)
    assert result.returncode == 0, result.stderr
    data = json.loads(out.read_text())
    assert data["rank"] == 2 and data["p"] == 4 and data["m"] == 2
    assert data["rank_over_p"] == 0.5 and data["rank_over_m"] == 1.0
    assert data["threshold"] == pytest.approx(1e-10 + 2e-6)
    source.write_text(json.dumps({"eigenvalues": [0, 0], "width": 1}))
    assert cli("spectrum-rank", "--input", source, "--output", out).returncode == 0
    assert json.loads(out.read_text())["rank"] == 0


@pytest.mark.parametrize(
    "data",
    [
        {"eigenvalues": [], "width": 1},
        {"eigenvalues": [1, float("nan")], "width": 1},
        {"eigenvalues": [1], "width": 0},
        {"eigenvalues": [1], "width": 1.5},
        {"eigenvalues": [1, 2, 3], "width": 2},
    ],
)
def test_invalid_spectrum_rejected(tmp_path, data):
    source, out = tmp_path / "bad.json", tmp_path / "out.json"
    source.write_text(json.dumps(data))
    assert cli("spectrum-rank", "--input", source, "--output", out).returncode != 0
    assert not out.exists()


def test_measure_input_matches_dense_and_normalizations(tmp_path):
    z = [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    w, b = [[0.4, -0.2], [0.1, 0.6]], [0.3, -0.4]
    source, out = tmp_path / "block.json", tmp_path / "measured.json"
    source.write_text(json.dumps({"z": z, "weight": w, "bias": b}))
    result = cli("measure-block", "--input", source, "--output", out)
    assert result.returncode == 0, result.stderr
    measured = json.loads(out.read_text())
    x, weight, bias = [torch.tensor(v, dtype=torch.float64) for v in (z, w, b)]
    dense = measure_block(x, weight, bias, "tanh")
    np.testing.assert_allclose(
        measured["eigenvalues"], dense.spectral.eigenvalues.numpy(), atol=1e-12
    )
    assert measured["rank"] == 6
    assert measured["rank_over_p"] == 1 and measured["rank_over_m"] == 3
    assert measured["z_norm"] == pytest.approx(np.linalg.norm(z))
    assert measured["preactivation_norm"] == pytest.approx(
        np.linalg.norm(np.array(z) @ np.array(w).T + b)
    )
    assert dense.value.item() == pytest.approx(
        np.tanh(np.array(z) @ np.array(w).T + b).sum()
    )


def test_kink_and_zero_measurement():
    settings = dict(rank_atol=1e-10, rank_rtol=1e-6, input_atol=1e-12, input_rtol=1e-10)
    result = measure([[1.0, 2.0], [1.0, 2.0]], [[0.0, 0.0]], [0.0], settings)
    assert result["rank"] == 0 and result["rank_u"] == 1
    assert result["relu_status"] == "nonsmooth" and result["relu_rank"] is None


def test_operator_checks_and_help(tmp_path):
    out = tmp_path / "checks.csv"
    result = cli("operator-checks", "--output", out)
    assert result.returncode == 0, result.stderr
    assert "fail" not in out.read_text()
    help_result = cli("--help")
    assert help_result.returncode == 0
    assert all(
        name in help_result.stdout
        for name in ("operator-checks", "spectrum-rank", "measure-block")
    )


def test_rank_threshold_is_strict_and_overridable(tmp_path):
    source, out = tmp_path / "spectrum.json", tmp_path / "rank.json"
    source.write_text(json.dumps({"eigenvalues": [-2, 0.5, 0, 0], "width": 2}))
    result = cli(
        "spectrum-rank",
        "--input",
        source,
        "--output",
        out,
        "--atol",
        "0.5",
        "--rtol",
        "0",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text())["rank"] == 1
    assert (
        cli(
            "spectrum-rank", "--input", source, "--output", out, "--rtol", "-1"
        ).returncode
        != 0
    )


def test_invalid_block_rejected_without_output(tmp_path):
    source, out = tmp_path / "bad.json", tmp_path / "out.json"
    source.write_text(json.dumps({"z": [[1, 2]], "weight": [[1]], "bias": [0]}))
    assert cli("measure-block", "--input", source, "--output", out).returncode != 0
    assert not out.exists()
