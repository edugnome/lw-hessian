"""Selections must be validated before any work starts."""

import pytest


def test_selection_multiple_and_all():
    from lw_hesse.batch.selection import select_jobs

    available = {
        "classification": {"Iris": {}, "Wine": {}},
        "regression": {"Diabetes": {}},
    }
    jobs = select_jobs(available, ["Diabetes", "Iris"], ["huge", "no"])
    assert jobs == [
        ("regression", "Diabetes", "huge"),
        ("regression", "Diabetes", "no"),
        ("classification", "Iris", "huge"),
        ("classification", "Iris", "no"),
    ]
    assert len(select_jobs(available, ["all"], ["all"])) == 9


def test_selection_rejects_unknown_and_mixed_all():
    from lw_hesse.batch.selection import select_jobs

    config = {"classification": {"Iris": {}}}
    for datasets, variants in [
        (["Typo"], ["no"]),
        (["Iris"], ["typo"]),
        (["all", "Iris"], ["no"]),
        (["Iris"], ["all", "no"]),
        ([], ["no"]),
    ]:
        with pytest.raises(ValueError):
            select_jobs(config, datasets, variants)
