import math

import pytest

from lw_hesse.controls.protocol import packaged_protocol
from lw_hesse.controls import selection as ws
from lw_hesse.controls.protocol import Protocol


@pytest.fixture(scope="module")
def p():
    return packaged_protocol()


def rows(values):
    return {(w, seed): float(v) for w, v in values.items() for seed in (11, 23, 37)}


def test_flat_accuracy_edge_midpoint_and_choice(p):
    scores = rows({w: 0.8 for w in (4, 8, 16, 32, 64, 128, 256)})
    assert ws.next_stage(p, "iris", {}) == ("coarse", [4, 8, 16, 32, 64, 128, 256])
    assert ws.next_stage(p, "iris", scores) == ("edge", [2])
    scores.update(rows({2: 0.8}))
    assert ws.next_stage(p, "iris", scores) == ("midpoint", [3])
    scores.update(rows({3: 0.8}))
    assert ws.next_stage(p, "iris", scores) == ("complete", [])
    d = ws.decision(p, "iris", scores)
    assert (d["narrow"], d["reference"], d["wide"]) == (1, 2, 4)
    assert d["best_width"] == 2 and d["best_mean"] == 0.8
    assert d["tolerance"] == 1 / 30
    assert d["range"] == [2, 256]


def test_edge_recomputes_peak_before_midpoint(p):
    scores = rows({4: -1, 8: -2, 16: -3, 32: -4, 64: -5, 128: -6, 256: -7})
    assert ws.next_stage(p, "diabetes", scores) == ("edge", [2])
    scores.update(rows({2: -3}))
    assert ws.next_stage(p, "diabetes", scores) == ("midpoint", [3, 6])
    scores.update(rows({3: -2, 6: -0.5}))
    d = ws.decision(p, "diabetes", scores)
    assert (d["best_width"], d["reference"], d["narrow"], d["wide"]) == (6, 6, 3, 12)
    assert d["best_mean"] == -0.5


def test_upper_edge_and_no_second_extension(p):
    scores = rows({w: i / 10 for i, w in enumerate((4, 8, 16, 32, 64, 128, 256))})
    assert ws.next_stage(p, "diabetes", scores) == ("edge", [512])
    scores.update(rows({512: 0.9}))
    assert ws.next_stage(p, "diabetes", scores) == ("midpoint", [362])
    scores.update(rows({362: 0.8}))
    d = ws.decision(p, "diabetes", scores)
    assert (d["reference"], d["wide"]) == (512, 1024)


def test_internal_peak_two_midpoints_and_smaller_tie(p):
    scores = rows({4: -1, 8: -0.5, 16: 0.3, 32: 0.3, 64: 0, 128: -1, 256: -2})
    assert ws.next_stage(p, "diabetes", scores) == ("midpoint", [11, 23])
    scores.update(rows({11: 0.1, 23: 0.0}))
    assert ws.decision(p, "diabetes", scores)["best_width"] == 16


def test_accuracy_rational_ties_and_tolerance(p):
    # Same aggregate count, but summing the float encodings in seed order differs.
    scores = rows({4: 0.0, 8: 0.0, 16: 0.0, 32: 0.0, 64: 0.0, 128: 0.0, 256: 0.0})
    for seed, a, b in zip((11, 23, 37), (1, 2, 3), (3, 2, 1), strict=True):
        scores[16, seed] = a / 30
        scores[32, seed] = b / 30
    assert ws.next_stage(p, "iris", scores) == ("midpoint", [11, 23])
    scores.update(rows({11: 1 / 30, 23: 0}))
    d = ws.decision(p, "iris", scores)
    assert d["best_width"] == 16
    assert d["reference"] == 11  # exactly one correct prediction per seed below best


def test_r2_tolerance_is_not_fuzzed(p):
    scores = rows(
        {4: -2, 8: 0.5 - 0.020000000001, 16: 0.5, 32: -1, 64: -2, 128: -3, 256: -4}
    )
    assert ws.next_stage(p, "diabetes", scores) == ("midpoint", [11, 23])
    scores.update(rows({11: -1, 23: -1}))
    assert ws.decision(p, "diabetes", scores)["reference"] == 16


def test_small_width_duplicate_midpoints_and_half_up(p):
    raw = p.raw.replace(b"widths = [4, 8, 16, 32, 64, 128, 256]", b"widths = [2, 3]")
    raw = raw.replace(b"extensions = [2, 512]", b"extensions = [1, 6]")
    tiny = Protocol(raw)
    scores = rows({2: 0, 3: 1})
    assert ws.next_stage(tiny, "diabetes", scores) == ("edge", [6])
    scores.update(rows({6: -1}))
    assert ws.next_stage(tiny, "diabetes", scores) == ("midpoint", [4])
    scores.update(rows({4: -1}))
    d = ws.decision(tiny, "diabetes", scores)
    assert (d["narrow"], d["reference"], d["wide"]) == (2, 3, 6)


@pytest.mark.parametrize(
    "kind",
    [
        "missing_seed",
        "missing_width",
        "extra_seed",
        "extra_width",
        "nan",
        "partial_midpoint",
        "early_midpoint",
    ],
)
def test_incomplete_or_unexpected_rows_fail(p, kind):
    scores = rows({4: -1, 8: -0.5, 16: 0.3, 32: 0.2, 64: 0, 128: -1, 256: -2})
    if kind == "missing_seed":
        del scores[16, 11]
    elif kind == "missing_width":
        for seed in (11, 23, 37):
            del scores[16, seed]
    elif kind == "extra_seed":
        scores[16, 101] = 0.3
    elif kind == "extra_width":
        scores.update(rows({17: 0.3}))
    elif kind == "nan":
        scores[16, 11] = math.nan
    elif kind == "partial_midpoint":
        scores.update(rows({11: 0.1}))
    else:
        scores.update(rows({11: 0.1, 23: 0.1, 17: 0.1}))
    with pytest.raises(ValueError):
        ws.next_stage(p, "diabetes", scores)
    with pytest.raises(ValueError):
        ws.decision(p, "diabetes", scores)


def test_decision_requires_complete_wave(p):
    with pytest.raises(ValueError):
        ws.decision(p, "iris", {})
    with pytest.raises(ValueError):
        ws.decision(p, "iris", rows({w: 0.8 for w in (4, 8, 16, 32, 64, 128, 256)}))


def test_reject_invalid_accuracy_and_unexpected_key_types(p):
    scores = rows({w: 0.8 for w in (4, 8, 16, 32, 64, 128, 256)})
    scores[4, 11] = 0.81
    with pytest.raises(ValueError):
        ws.next_stage(p, "iris", scores)
    scores[4, 11] = 0.8
    scores[True, 11] = 0.8
    with pytest.raises(ValueError):
        ws.next_stage(p, "iris", scores)


def test_accuracy_tolerance_uses_actual_validation_length(p, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        ws,
        "prepare_task",
        lambda p, task: SimpleNamespace(ids=((), tuple(range(7)), ())),
    )
    scores = rows({4: 0, 8: 4 / 7, 16: 5 / 7, 32: 0, 64: 0, 128: 0, 256: 0})
    assert ws.next_stage(p, "iris", scores) == ("midpoint", [11, 23])
    scores.update(rows({11: 0, 23: 0}))
    d = ws.decision(p, "iris", scores)
    assert d["tolerance"] == 1 / 7 and d["reference"] == 8


def test_r2_exact_boundary_is_included(p):
    scores = rows({4: -1, 8: 0.48, 16: 0.5, 32: -1, 64: -1, 128: -1, 256: -1})
    scores.update(rows({11: -1, 23: -1}))
    assert ws.decision(p, "diabetes", scores)["reference"] == 8


def test_small_duplicate_midpoints_need_no_wave(p):
    raw = p.raw.replace(b"widths = [4, 8, 16, 32, 64, 128, 256]", b"widths = [2, 3]")
    raw = raw.replace(b"extensions = [2, 512]", b"extensions = [1, 6]")
    tiny = Protocol(raw)
    scores = rows({2: 1, 3: 0})
    assert ws.next_stage(tiny, "diabetes", scores) == ("edge", [1])
    scores.update(rows({1: 0}))
    assert ws.next_stage(tiny, "diabetes", scores) == ("complete", [])
    assert ws.decision(tiny, "diabetes", scores)["reference"] == 2


def test_updated_external_peak_is_refined_without_second_extension(p):
    scores = rows({4: -1, 8: -2, 16: -3, 32: -4, 64: -5, 128: -6, 256: -7})
    scores.update(rows({2: 0}))
    assert ws.next_stage(p, "diabetes", scores) == ("midpoint", [3])
    scores.update(rows({3: 1}))
    d = ws.decision(p, "diabetes", scores)
    assert (d["best_width"], d["reference"]) == (3, 3)
