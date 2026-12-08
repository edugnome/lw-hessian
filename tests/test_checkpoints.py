import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from lw_hesse.archive.checkpoints import (
    CORPUS,
    read_archive,
    select_members,
    export_rows,
)


def fake_archive(tmp_path: Path):
    path = tmp_path / "inputs.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as out:
        for variant, steps in [("no", [50, 100]), ("sure", [50]), ("huge", [50, 100])]:
            for step in steps:
                out.writestr(
                    f"results/{CORPUS}/Iris/{variant}/{step}-data.pkl",
                    f"payload-{variant}-{step}".encode(),
                )
        out.writestr(
            f"results/{CORPUS}/common_results.txt",
            "timestamp - Starting training for dataset 'Iris' (classification)\n",
        )
        out.writestr(
            f"results/{CORPUS}/Iris/no/.ipynb_checkpoints/50-data.pkl", "ignored"
        )
    return path


def fake_extract(stream, expected_step):
    assert stream.read(8) == b"payload-"
    stream.read(128)
    return dict(
        step=expected_step,
        weight_shapes=[[2, 4], [2, 2], [3, 2]],
        layer1_role="hidden",
        hessian_dim=6,
        eigen_min=-1,
        eigen_max=2,
        eigen_rms=1,
        trace_per_param=0,
        active_fraction=1 / 3,
        matrix_check="recomputed",
        max_eig_error=0.0,
    )


def test_selection_task_unit_and_no_renaming(tmp_path):
    src = fake_archive(tmp_path)
    with ZipFile(src) as z:
        selected = select_members(z)
    assert [(s["variant"], s["step"], s["task"]) for s in selected] == [
        (v, 50, "classification") for v in ["no", "sure", "huge"]
    ]
    out = tmp_path / "out.csv"
    export_rows(read_archive(src), out, extract=fake_extract)
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert rows[-1]["member_sha256"] == hashlib.sha256(b"payload-huge-50").hexdigest()
    assert (
        rows[0]["operator_reconstructed"] == "false" and rows[0]["unit"] == "checkpoint"
    )
    assert rows[0]["activation"] == "unknown" and rows[0]["hidden_widths"] == "2;2"


def test_error_does_not_emit_partial_table(tmp_path):
    src = fake_archive(tmp_path)

    def broken(stream, expected_step):
        value = stream.read(128)
        if b"sure" in value:
            raise ValueError("invalid record")
        return fake_extract(io.BytesIO(value), expected_step)

    out = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="invalid record"):
        export_rows(read_archive(src), out, extract=broken)
    assert not out.exists()


def test_unmatched_common_step_cannot_silently_drop_a_variant(tmp_path):
    src = fake_archive(tmp_path)
    with ZipFile(src, "a") as z:
        z.writestr(f"results/{CORPUS}/Other/no/100-data.pkl", "other")
    with ZipFile(src) as z, pytest.raises(ValueError, match="common step"):
        select_members(z)


def test_bundle_contains_original_bytes(tmp_path):
    from lw_hesse.archive.checkpoints import pack_selection, read_bundle

    original = fake_archive(tmp_path)
    bundle = tmp_path / "bundle.zip"
    with bundle.open("xb") as f:
        pack_selection(original, f)
    a = tmp_path / "first.csv"
    b = tmp_path / "second.csv"
    export_rows(read_archive(original), a, extract=fake_extract)
    export_rows(read_bundle(bundle), b, extract=fake_extract)
    assert a.read_bytes() == b.read_bytes()


def test_archive_coverage_distinguishes_dataset_start_variant_log_and_checkpoint(
    tmp_path,
):
    from lw_hesse.archive.checkpoints import archive_coverage

    path = tmp_path / "coverage.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            f"results/{CORPUS}/common_results.txt",
            "Starting training for dataset 'Iris' (classification)\n",
        )
        archive.writestr(f"results/{CORPUS}/Iris/no/50-data.pkl", "sample")
        archive.writestr(f"results/{CORPUS}/Iris/sure/logs.log", "log")
    with ZipFile(path) as archive:
        coverage = archive_coverage(archive)
    assert [
        (r["variant"], r["has_variant_log"], r["snapshots"], r["has_step50"])
        for r in coverage
    ] == [("no", False, 1, True), ("sure", True, 0, False), ("huge", False, 0, False)]


def test_corrupt_payload_reports_archival_key(tmp_path):
    source = fake_archive(tmp_path)

    def reject(stream, expected_step):
        raise ValueError("bad tensor stride")

    with pytest.raises(ValueError, match=r"Iris/no/50-data\.pkl.*bad tensor stride"):
        export_rows(read_archive(source), tmp_path / "bad.csv", extract=reject)


def test_protocol_matches_archive_and_expected_step():
    import tomllib
    from pathlib import Path

    config = tomllib.loads(
        (Path(__file__).resolve().parent / "fixtures/archive-protocol.toml").read_text()
    )["checkpoints"]
    from lw_hesse.archive.checkpoints import STEP, VARIANTS

    assert (
        config["corpus"],
        config["step"],
        config["variants"],
        config["selection"],
        config["block"],
    ) == (CORPUS, STEP, list(VARIANTS), "earliest_common_step", "layer.1")
    assert (
        config["rank_atol"],
        config["rank_rtol"],
        config["dense_verify_max_dim"],
    ) == (1e-10, 1e-6, 256)
    from importlib import resources

    protocol = tomllib.loads(
        resources.files("lw_hesse").joinpath("config/width-study.toml").read_text()
    )["archive"]
    assert config["step"] in protocol["steps"]
    assert config["rank_atol"] == protocol["rank_atol"]
    assert config["rank_rtol"] == protocol["primary_rtol"]
    assert config["dense_verify_max_dim"] == protocol["max_dense_params"]


def test_addressed_selection_and_step100_bundle(tmp_path):
    from lw_hesse.archive.checkpoints import pack_selection, read_bundle

    source = fake_archive(tmp_path)
    with ZipFile(source) as z:
        selected = select_members(z, steps=(50, 100))
    assert [(r["variant"], r["step"]) for r in selected] == [
        ("no", 50),
        ("no", 100),
        ("sure", 50),
        ("huge", 50),
        ("huge", 100),
    ]
    bundle = tmp_path / "step100.zip"
    with bundle.open("wb") as out:
        pack_selection(source, out, steps=(100,))
    assert [
        (r["variant"], r["step"], stream.read()) for r, stream in read_bundle(bundle)
    ] == [("no", 100, b"payload-no-100"), ("huge", 100, b"payload-huge-100")]


def test_transport_copies_checkpoint_deflate_without_opening_member(
    tmp_path, monkeypatch
):
    from lw_hesse.archive.checkpoints import pack_selection

    source = fake_archive(tmp_path)
    real_open = ZipFile.open

    def checked_open(self, name, *args, **kwargs):
        filename = name.filename if hasattr(name, "filename") else name
        if self.mode == "r" and filename.endswith("-data.pkl"):
            raise AssertionError("checkpoint was decompressed during transport")
        return real_open(self, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", checked_open)
    with (tmp_path / "bundle.zip").open("wb") as output:
        pack_selection(source, output, steps=(100,))


def test_archive_pack_cli(tmp_path):
    import subprocess
    import sys
    from lw_hesse.archive.checkpoints import read_bundle

    archive = fake_archive(tmp_path)
    bundle = tmp_path / "pack.zip"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lw_hesse.archive",
            "pack",
            "--archive",
            str(archive),
            "--output",
            str(bundle),
            "--steps",
            "50",
            "100",
        ],
        check=True,
    )
    records = [(r["variant"], r["step"]) for r, _ in read_bundle(bundle)]
    assert len(records) == 5 and ("sure", 100) not in records
