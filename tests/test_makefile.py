"""Make targets use explicit inputs and never replace an earlier run."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

MAKEFILE = Path(__file__).resolve().parents[1] / "Makefile"


def make(directory, *args):
    return subprocess.run(
        ["make", "--no-print-directory", "-f", str(MAKEFILE), *args],
        cwd=directory,
        env={**os.environ, "PYTHON": sys.executable, "EVIDENCE_ROOT": "", "OUT": ""},
        text=True,
        capture_output=True,
    )


def test_help_and_dry_runs_do_not_start_experiments(tmp_path):
    help_text = make(tmp_path)
    assert help_text.returncode == 0 and "make reproduce" in help_text.stdout
    for target in ("batch-train", "controls-fresh", "reproduce", "smoke"):
        result = make(tmp_path, "-n", target, "OUT=never created")
        assert result.returncode == 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("target", ["reproduce", "archive-summary", "verify-saved"])
def test_missing_evidence_is_not_a_successful_replay(tmp_path, target):
    evidence = tmp_path / "empty evidence"
    evidence.mkdir()
    out = tmp_path / "result"
    run = make(tmp_path, target, f"EVIDENCE_ROOT={evidence}", f"OUT={out}")
    assert run.returncode != 0 and "Нет входного файла" in run.stderr
    assert not out.exists()


def test_archive_summary_with_spaces_and_no_overwrite(tmp_path):
    root = tmp_path / "input tables"
    folder = root / "data/evidence"
    folder.mkdir(parents=True)
    keys = {"dataset": "Toy", "variant": "no", "step": "50"}
    audit = {
        **keys,
        "task": "regression",
        "atol": "1e-10",
        "rtol": "1e-6",
        "rank": "1",
        "d": "1",
        "m": "1",
        "p": "2",
        "comparator": "2",
    }
    for name, row in [
        ("checkpoints-rank-audit", audit),
        ("checkpoints-rank-census", {**keys, "status": "present"}),
    ]:
        with (folder / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)

    out = tmp_path / "result files"
    arguments = ["archive-summary", f"EVIDENCE_ROOT={root}", f"OUT={out}"]
    first = make(tmp_path, *arguments)
    assert first.returncode == 0, first.stderr
    report = out / "archive-summary.json"
    before = report.read_bytes()
    assert json.loads(before)["steps"]["50"]["records"] == 1
    assert make(tmp_path, *arguments).returncode != 0
    assert report.read_bytes() == before


def test_batch_train_requires_external_tables_before_creating_output(tmp_path):
    out = tmp_path / "run"
    run = make(tmp_path, "batch-train", f"DATA_DIR={tmp_path}", f"OUT={out}")
    assert run.returncode != 0 and "spambase.csv" in run.stderr
    assert not out.exists()
