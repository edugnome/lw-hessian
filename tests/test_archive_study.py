import csv
import json
import subprocess
import sys

import pytest

from lw_hesse.archive.study import summarize


def make_rows():
    rows = []
    for step in (50, 100):
        for dataset, variants in (("A", ("no", "sure", "huge")), ("B", ("no", "sure"))):
            for index, variant in enumerate(variants, 1):
                m, d = index, 1
                rows.append(
                    dict(
                        dataset=dataset,
                        variant=variant,
                        task="classification",
                        step=str(step),
                        rtol="1e-06",
                        atol="1e-10",
                        d=str(d),
                        m=str(m),
                        p=str(2 * m),
                        rank=str(index),
                        comparator=str(2 * index),
                    )
                )
    return rows


def test_summarize_cohorts_pairs_and_exclusions():
    result = summarize(make_rows())
    assert result["steps"]["50"]["records"] == 5
    assert result["steps"]["50"]["complete_triples"] == 1
    assert result["steps"]["50"]["excluded_from_triples"] == ["B"]
    assert result["steps"]["50"]["comparisons"]["no_vs_sure"]["rank"]["higher"] == 1
    assert (
        result["steps"]["50"]["comparisons"]["no_vs_sure"]["rank_over_p"]["equal"] == 1
    )
    assert (
        result["steps"]["50"]["comparisons"]["sure_vs_huge"]["rank_over_m"]["equal"]
        == 1
    )
    assert result["paired_complete_triples"] == 1


def test_reject_duplicate_and_invalid_rank():
    rows = make_rows()
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[0]])
    rows[0]["rank"] = "99"
    with pytest.raises(ValueError):
        summarize(rows)


def test_cli_summary(tmp_path):
    path = tmp_path / "audit.csv"
    rows = make_rows()
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lw_hesse.archive",
            "summary",
            "--audit",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["steps"]["100"]["records"] == 5


def test_complete_comparator_and_paired_rank_changes():
    rows = make_rows()
    next(
        r
        for r in rows
        if r["dataset"] == "A" and r["variant"] == "no" and r["step"] == "100"
    )["rank"] = "2"
    result = summarize(rows)
    assert result["steps"]["50"]["complete_comparator_matches"] == 0
    assert result["paired_rank_changes"] == {"higher": 1, "equal": 2, "lower": 0}


def test_census_requires_exact_membership():
    rows = make_rows()
    census = [
        dict(
            dataset=r["dataset"], variant=r["variant"], step=r["step"], status="present"
        )
        for r in rows[:-1]
    ]
    with pytest.raises(ValueError, match="census and audit"):
        summarize(rows, census=census)


def test_reject_inconsistent_absolute_cutoffs():
    rows = make_rows()
    rows[-1]["atol"] = "0.01"
    with pytest.raises(ValueError, match="atol"):
        summarize(rows)


def test_common_models_include_incomplete_triples():
    rows = make_rows()
    next(
        r
        for r in rows
        if r["dataset"] == "B" and r["variant"] == "no" and r["step"] == "100"
    )["rank"] = "2"
    result = summarize(rows)
    assert result["common_models"]["count"] == 5
    assert result["common_models"]["comparator_matches"] == {"50": 0, "100": 1}
    assert result["common_models"]["rank_changes"] == {
        "higher": 1,
        "equal": 4,
        "lower": 0,
    }
    assert result["common_models"]["changed"][0] == {
        "dataset": "B",
        "variant": "no",
        "task": "classification",
        "rank_50": 1,
        "rank_100": 2,
    }
    assert result["paired_rank_changes"]["equal"] == 3


def test_audit_config_is_optional_in_parser():
    result = subprocess.run(
        [sys.executable, "-m", "lw_hesse.archive", "audit", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--config CONFIG" in result.stdout


def test_archive_package_dispatcher_preserves_summary(capsys, tmp_path):
    from lw_hesse.archive.cli import main

    audit = tmp_path / "audit.csv"
    rows = make_rows()
    with audit.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    main(["summary", "--audit", str(audit)])
    result = json.loads(capsys.readouterr().out)
    assert result["common_models"]["count"] == 5
    assert result["paired_complete_triples"] == 1
    assert result["steps"]["50"]["records"] == 5
