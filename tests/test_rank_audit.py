import csv
import hashlib
import json
import subprocess
import sys
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from test_archive_reader import document, wire
from lw_hesse.archive.checkpoints import CORPUS, pack_selection
from lw_hesse.archive.audit import block_audit, ranks, run_audit

CONFIG = Path(__file__).resolve().parent / "fixtures/archive.toml"


def test_threshold_strict_and_block_permutation():
    assert ranks(np.array([0.0, 1.0, 2.0]), 1.0, [0.0]) == [1]
    # W is row-major, then bias: neuron groups are [0,1,4] and [2,3,5].
    h = np.eye(6)
    h[0, 4] = h[4, 0] = 0.5
    assert block_audit(h, 2, 2, 1e-6)["off_block_ratio"] == 0
    h[0, 2] = h[2, 0] = 0.1
    assert block_audit(h, 2, 2, 1e-6)["off_block_ratio"] > 0
    assert block_audit(np.zeros((6, 6)), 2, 2, 1e-6)["status"] == "zero"
    assert block_audit(np.zeros((6, 6)), 2, 2, 1e-6)["off_block_ratio"] is None


def test_two_bundles_missing_baseline_and_atomicity(tmp_path):
    source = tmp_path / "in.zip"
    with ZipFile(source, "w", compression=ZIP_DEFLATED) as z:
        z.writestr(
            f"results/{CORPUS}/common_results.txt",
            "Starting training for dataset 'Iris' (classification)\nStarting training for dataset 'Other' (regression)\n",
        )
        for ds in ("Iris", "Other"):
            for v in ("no", "sure", "huge"):
                for step in (50, 100) if ds == "Other" or v != "sure" else (50,):
                    doc = document()
                    doc["iteration"] = step
                    z.writestr(f"results/{CORPUS}/{ds}/{v}/{step}-data.pkl", wire(doc))
    bundles = []
    for step in (50, 100):
        path = tmp_path / f"{step}.zip"
        with path.open("wb") as out:
            pack_selection(source, out, steps=(step,))
        bundles.append(path)
    baseline = tmp_path / "baseline.csv"
    digest = hashlib.sha256(wire(document())).hexdigest()
    with baseline.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "variant",
                "step",
                "hessian_dim",
                "active_fraction",
                "member_sha256",
                "member_crc32",
            ],
        )
        w.writeheader()
        for ds in ("Iris", "Other"):
            for v in ("no", "sure", "huge"):
                w.writerow(
                    dict(
                        dataset=ds,
                        variant=v,
                        step=50,
                        hessian_dim=2,
                        active_fraction=1,
                        member_sha256=digest,
                        member_crc32=f"{zlib.crc32(wire(document())):08x}",
                    )
                )
    output = tmp_path / "out"
    run_audit(CONFIG, output, baseline, bundles=bundles)
    with (output / "census.csv").open() as f:
        census = list(csv.DictReader(f))
    assert len(census) == 12
    assert (
        next(
            r
            for r in census
            if r["dataset"] == "Iris" and r["variant"] == "sure" and r["step"] == "100"
        )["status"]
        == "missing"
    )
    with (output / "rank-audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 33
    assert [
        (r["dataset"], r["variant"], int(r["step"]), float(r["rtol"])) for r in rows
    ] == [
        (ds, variant, step, rtol)
        for ds, variant, step in sorted(
            (ds, variant, step)
            for ds in ("Iris", "Other")
            for variant in ("no", "sure", "huge")
            for step in ((50,) if ds == "Iris" and variant == "sure" else (50, 100))
        )
        for rtol in (1e-7, 1e-6, 1e-5)
    ]
    assert all(
        r["paired_complete_triple"] == ("true" if r["dataset"] == "Other" else "false")
        for r in rows
    )
    assert all(r["paired_rank_delta"] == "0" for r in rows if r["variant"] != "sure")
    assert all(
        r["baseline_match"] == "true"
        for r in rows
        if r["step"] == "50" and float(r["rtol"]) == 1e-6
    )
    with (output / "groups.csv").open() as f:
        groups = list(csv.DictReader(f))
    assert all(
        r["count"] == "1" for r in groups if r["scope"] == "paired_complete_triples"
    )
    index = tmp_path / "index.csv"
    with ZipFile(source) as z, index.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "time_folder",
                "dataset",
                "variant",
                "step",
                "member",
                "bytes",
                "compressed_bytes",
                "crc32",
            ],
        )
        w.writeheader()
        for info in z.infolist():
            parts = info.filename.split("/")
            if len(parts) != 5 or not parts[-1].endswith("-data.pkl"):
                continue
            w.writerow(
                dict(
                    time_folder=parts[1],
                    dataset=parts[2],
                    variant=parts[3],
                    step=parts[4].split("-")[0],
                    member=info.filename,
                    bytes=info.file_size,
                    compressed_bytes=info.compress_size,
                    crc32=f"{info.CRC:08x}",
                )
            )
    indexed = tmp_path / "indexed"
    run_audit(CONFIG, indexed, baseline, bundles=bundles, index=index)
    cli_output = tmp_path / "archive-output"
    cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "lw_hesse.archive",
            "audit",
            "--archive",
            str(source),
            "--baseline",
            str(baseline),
            "--index",
            str(index),
            "--output",
            str(cli_output),
        ],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 0, cli.stderr
    assert {p.name: p.read_bytes() for p in cli_output.iterdir()} == {
        p.name: p.read_bytes() for p in indexed.iterdir()
    }
    with (indexed / "census.csv").open() as f:
        assert all(r["absence_scope"] == "index" for r in csv.DictReader(f))
    # Missing a single indexed record is not silently classified as absent.
    partial = tmp_path / "partial.zip"
    with ZipFile(bundles[0]) as src, ZipFile(partial, "w") as dst:
        selection = json.loads(src.read("selection.json"))[:-1]
        dst.writestr("selection.json", json.dumps(selection))
        for i in range(len(selection)):
            dst.writestr(f"{i:03}.gz", src.read(f"{i:03}.gz"))
    with pytest.raises(ValueError, match="index records missing"):
        run_audit(
            CONFIG, tmp_path / "partial", baseline, bundles=[partial], index=index
        )
    corrupt = tmp_path / "corrupt.zip"
    with ZipFile(bundles[0]) as src, ZipFile(corrupt, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "000.gz":
                data = data[:-8] + b"\x00" * 8
            dst.writestr(name, data)
    with pytest.raises(ValueError, match=r"Iris/no/50-data.pkl"):
        run_audit(CONFIG, tmp_path / "corrupt-out", baseline, bundles=[corrupt])
    assert not (tmp_path / "corrupt-out").exists()
    previous = {p.name: p.read_bytes() for p in output.iterdir()}
    baseline_text = baseline.read_text()
    baseline.write_text(baseline_text.replace(",1,", ",0.3,"))
    with pytest.raises(ValueError, match="integer"):
        run_audit(CONFIG, output, baseline, bundles=bundles)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == previous
    baseline.write_text(baseline_text.replace(",1,", ",0,"))
    with pytest.raises(ValueError, match="baseline rank mismatch"):
        run_audit(CONFIG, tmp_path / "rank-mismatch", baseline, bundles=bundles)
    assert not (tmp_path / "rank-mismatch").exists()


def test_audit_module_entrypoint_help():
    result = subprocess.run(
        [sys.executable, "-m", "lw_hesse.archive.audit", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_hidden_structure_thresholds_and_unknown_order(tmp_path):
    from test_archive_reader import Encoded, tensor

    source = tmp_path / "hidden.zip"
    docs = {}
    for step in (50, 100):
        doc = document()
        doc["layer.2"] = {
            "weights": Encoded(tensor([[1]])),
            "bias": Encoded(tensor([0])),
        }
        doc["iteration"] = step
        if step == 100:
            doc["layer.1"]["hessian"] = Encoded(tensor([[1, 0], [0, 1e-6]]))
            doc["layer.1"]["hessian_eigens"] = Encoded(tensor([1e-6, 1]))
            doc["layer.1"]["hessian_eigens_spectral"] = {"min": 1e-6, "max": 1.0}
        docs[step] = wire(doc)
    with ZipFile(source, "w", compression=ZIP_DEFLATED) as z:
        z.writestr(
            f"results/{CORPUS}/common_results.txt",
            "Starting training for dataset 'Iris' (classification)\n",
        )
        for step, data in docs.items():
            z.writestr(f"results/{CORPUS}/Iris/no/{step}-data.pkl", data)
    baseline = tmp_path / "baseline.csv"
    with baseline.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "variant",
                "step",
                "hessian_dim",
                "active_fraction",
                "member_sha256",
                "member_crc32",
            ],
        )
        w.writeheader()
        w.writerow(
            dict(
                dataset="Iris",
                variant="no",
                step=50,
                hessian_dim=2,
                active_fraction=1,
                member_sha256=hashlib.sha256(docs[50]).hexdigest(),
                member_crc32=f"{zlib.crc32(docs[50]):08x}",
            )
        )
    output = tmp_path / "checked"
    run_audit(CONFIG, output, baseline, archive=source)
    with (output / "rank-audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    later = {float(r["rtol"]): r for r in rows if r["step"] == "100"}
    assert [later[r]["rank"] for r in (1e-7, 1e-6, 1e-5)] == ["2", "1", "1"]
    assert later[1e-6]["paired_rank_delta"] == "-1"
    with (output / "neuron-block-audit.csv").open() as f:
        blocks = list(csv.DictReader(f))
    assert all(
        r["status"] == "assumed_order" and r["off_block_ratio"] == "0.0" for r in blocks
    )
    assert all(
        r["provenance"] == "unidentified" and r["activation"] == "unknown"
        for r in blocks
    )
    config = tmp_path / "unknown.toml"
    config.write_text(
        CONFIG.read_text().replace(
            "row-major W then b; explicit neuron grouping", "unknown"
        )
    )
    output = tmp_path / "unknown"
    run_audit(config, output, baseline, archive=source)
    with (output / "neuron-block-audit.csv").open() as f:
        blocks = list(csv.DictReader(f))
    assert all(
        r["status"] == "unknown_order" and not r["off_block_ratio"] for r in blocks
    )


@pytest.mark.parametrize(
    "case,message",
    [
        ("architecture", "architecture"),
        ("entire_step", "missing"),
        ("phantom", "baseline"),
        ("zero_order", "zero"),
    ],
)
def test_reviewed_archive_contracts(tmp_path, case, message):
    from test_archive_reader import Encoded, tensor

    source = tmp_path / "input.zip"
    index = tmp_path / "index.csv"
    base = tmp_path / "base.csv"
    base.write_text(
        "dataset,variant,step,hessian_dim,active_fraction,member_sha256,member_crc32\n"
    )
    index.write_text("time_folder,dataset,variant,step,member,bytes,crc32\n")
    with ZipFile(source, "w", compression=ZIP_DEFLATED) as z:
        z.writestr(
            f"results/{CORPUS}/common_results.txt",
            "Starting training for dataset 'A' (classification)\n",
        )
        for s in (50, 100):
            doc = document()
            doc["iteration"] = s
            # Only the output width differs. The measured d,m,p remain identical.
            n = 2 if s == 100 and case == "architecture" else 1
            doc["layer.2"] = {
                "weights": Encoded(tensor([[0]] * n)),
                "bias": Encoded(tensor([0] * n)),
            }
            if case == "zero_order":
                doc["layer.1"].update(
                    hessian=Encoded(tensor([[0, 0], [0, 0]])),
                    hessian_eigens=Encoded(tensor([0, 0])),
                    hessian_eigens_spectral={"min": 0.0, "max": 0.0},
                )
            payload = wire(doc)
            name = f"results/{CORPUS}/A/no/{s}-data.pkl"
            crc = f"{zlib.crc32(payload):08x}"
            z.writestr(name, payload)
            with index.open("a") as f:
                f.write(f"{CORPUS},A,no,{s},{name},{len(payload)},{crc}\n")
            if s == 50:
                line = f"A,no,50,2,{0 if case == 'zero_order' else 1},{hashlib.sha256(payload).hexdigest()},{crc}\n"
                with base.open("a") as f:
                    f.write(line)
                    if case == "phantom":
                        f.write(line.replace("A,no", "Phantom,no"))
    bundle = tmp_path / "bundle.zip"
    out = tmp_path / "out"
    with bundle.open("xb") as f:
        pack_selection(source, f, steps=(50,) if case == "entire_step" else (50, 100))
    if case != "zero_order":
        with pytest.raises(ValueError, match=message):
            run_audit(CONFIG, out, base, index=index, bundles=[bundle])
        assert not out.exists()
    else:
        config = tmp_path / "unknown.toml"
        config.write_text(
            CONFIG.read_text().replace(
                "row-major W then b; explicit neuron grouping", "unknown"
            )
        )
        run_audit(config, out, base, index=index, bundles=[bundle])
        with (out / "neuron-block-audit.csv").open() as f:
            assert all(
                r["status"] == "zero" and not r["off_block_ratio"]
                for r in csv.DictReader(f)
            )
