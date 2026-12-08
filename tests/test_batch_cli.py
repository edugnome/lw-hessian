"""Contract tests for the public batch entry point."""

import json
import os
import subprocess
import sys

import pytest


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "lw_hesse.batch", *args],
        text=True,
        capture_output=True,
        env=os.environ.copy(),
    )


def test_listing_and_dry_plan_do_not_require_data(tmp_path):
    listed = cli("--list")
    assert listed.returncode == 0, listed.stderr
    assert "Iris" in listed.stdout and "Diabetes" in listed.stdout
    planned = cli("--dataset", "Iris", "--variant", "no", "--dry-run")
    assert planned.returncode == 0, planned.stderr
    assert "Iris" in planned.stdout and "no" in planned.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("dataset", ["Iris", "Diabetes"])
def test_smoke_produces_real_measurement(tmp_path, dataset):
    data = tmp_path / "data"
    data.mkdir()
    output = tmp_path / "out"
    result = cli(
        "--dataset",
        dataset,
        "--variant",
        "no",
        "--data-dir",
        str(data),
        "--output-dir",
        str(output),
        "--device",
        "cpu",
        "--smoke",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    records = list(output.rglob("*-data.json"))
    assert records, result.stdout
    record = json.loads(records[0].read_text())
    assert record["iteration"] >= 1
    assert "train_loss" in record["scores"]
    assert record["layer.0"]["weights"]
    assert record["layer.0"]["hessian"] is None
    assert record["layer.0"]["hessian_compact"]["status"] in (
        "structural_zero",
        "undefined_at_kink",
        "computed",
    )
    assert record["layer.0"]["gradient"]


def test_missing_data_is_an_error(tmp_path):
    result = cli(
        "--dataset",
        "SpamBase",
        "--variant",
        "no",
        "--data-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "out"),
        "--smoke",
    )
    assert result.returncode != 0
    assert "spambase.csv" in result.stderr


def test_only_enabled_batch_datasets():
    from lw_hesse.batch.registry import DATASET_CONFIG

    assert sum(map(len, DATASET_CONFIG.values())) == 32
    assert "MNIST" not in DATASET_CONFIG["classification"]
    assert "CIFAR-100" not in DATASET_CONFIG["classification"]


def test_dense_hessian_limit_is_checked(tmp_path):
    result = cli(
        "--dataset",
        "Iris",
        "--variant",
        "no",
        "--data-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "out"),
        "--smoke",
        "--hessian",
        "dense",
        "--dense-max-parameters",
        "1",
    )
    assert result.returncode != 0
    assert "dense" in result.stderr.lower() and "limit" in result.stderr.lower()


def test_observed_wide_smoke_writes_compact_hessian(tmp_path):
    result = cli(
        "--dataset",
        "Make Circles",
        "--variant",
        "huge",
        "--profile",
        "observed",
        "--data-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "out"),
        "--smoke",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads(next((tmp_path / "out").rglob("*-data.json")).read_text())
    layer = record["layer.1"]
    assert layer["hessian"] is None
    assert layer["hessian_compact"]["parameter_count"] == 16448
    assert layer["hessian_compact"]["status"] in (
        "structural_zero",
        "undefined_at_kink",
    )


def test_class_adaptation_is_recorded(tmp_path):
    result = cli(
        "--dataset",
        "Make Biclusters",
        "--variant",
        "no",
        "--class-policy",
        "fit-labels",
        "--adapt-output",
        "--data-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "out"),
        "--smoke",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads(next((tmp_path / "out").rglob("*-data.json")).read_text())
    info = record["methodology"]["classification"]
    assert info["original_labels"] == [0, 1, 2, 3]
    assert info["runtime_output_dim"] == 4 and info["configured_output_dim"] == 2
    assert info["output_adapted"]
    assert set(info) == {
        "policy",
        "original_labels",
        "encoded_labels",
        "configured_output_dim",
        "runtime_output_dim",
        "output_adapted",
    }


def test_explicit_dense_mode_writes_matrix(tmp_path):
    result = cli(
        "--dataset",
        "Iris",
        "--variant",
        "no",
        "--data-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "out"),
        "--smoke",
        "--hessian",
        "dense",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads(next((tmp_path / "out").rglob("*-data.json")).read_text())
    assert record["methodology"]["hessian_mode"] == "dense"
    assert record["layer.0"]["hessian"]


def test_cli_choice_contract():
    from lw_hesse.batch.__main__ import build_parser

    parser = build_parser()
    actions = {action.dest: action for action in parser._actions}
    assert actions["profile"].choices == ("configured", "observed")
    assert actions["regression_loss"].choices == ("paired", "all-pairs")
    result = cli(
        "--dataset", "Iris", "--variant", "no", "--profile", "configured", "--dry-run"
    )
    assert result.returncode == 0, result.stderr
    assert "(configured)" in result.stdout
    for option in ("--profile", "--regression-loss"):
        rejected = cli(option, "unknown-choice", "--dry-run")
        assert rejected.returncode != 0
        assert "invalid choice" in rejected.stderr
