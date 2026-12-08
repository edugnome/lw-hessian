import io

import numpy as np
import pytest

from lw_hesse.archive.block_precision import BlockCapture, compare_blocks
from lw_hesse.archive.reader import extract_stream
from test_archive_reader import Encoded, Seekless, document, tensor, wire


def make_doc(matrix, d, m, saved=None):
    p = m * (d + 1)
    saved = np.linalg.eigvalsh(matrix) if saved is None else np.asarray(saved)
    doc = document()
    doc["layer.0"] = {
        "weights": Encoded(tensor(np.zeros((d, 1)))),
        "bias": Encoded(tensor(np.zeros(d))),
    }
    doc["layer.1"] = {
        "weights": Encoded(tensor(np.zeros((m, d)))),
        "bias": Encoded(tensor(np.zeros(m))),
        "hessian": Encoded(tensor(matrix)),
        "hessian_eigens": Encoded(tensor(saved)),
        "hessian_eigens_spectral": {"min": float(min(saved)), "max": float(max(saved))},
    }
    doc["layer.2"] = {
        "weights": Encoded(tensor(np.zeros((1, m)))),
        "bias": Encoded(tensor([0])),
    }
    assert matrix.shape == (p, p)
    return doc


def extract(matrix, d, m, saved=None):
    capture = BlockCapture(d, m)
    result = extract_stream(
        Seekless(wire(make_doc(matrix, d, m, saved))),
        50,
        audit=True,
        block_capture=capture,
    )
    return result, capture


def test_blocks_match_dense_and_saved_differences():
    d, m = 2, 3
    a = np.zeros((9, 9), dtype=np.float32)
    for i in range(m):
        idx = [2 * i, 2 * i + 1, 6 + i]
        a[np.ix_(idx, idx)] = [
            [-2 - i, 0.25, 0.125],
            [0.25, 1 + i, 0.5],
            [0.125, 0.5, 0.001],
        ]
    saved = np.linalg.eigvalsh(a).astype(np.float32)
    saved[0] -= 0.01
    result, cap = extract(a, d, m, saved)
    assert result["block_status"] == "ok"
    rows = compare_blocks(
        cap.blocks, result["stored_eigenvalues"], 1e-10, (1e-7, 1e-6, 1e-5)
    )
    dense = np.linalg.eigvalsh(a.astype(np.float64))
    assert np.allclose(np.sort(cap.eigenvalues()), dense, atol=1e-12)
    assert rows[0]["max_abs_eigen_error"] == pytest.approx(
        np.max(np.abs(dense - np.sort(saved)))
    )
    assert np.min(dense) < 0 < np.max(dense)


def test_strict_threshold():
    blocks = np.array([np.diag([-2.0, 1.0, 0.5])])
    rows = compare_blocks(blocks, np.array([-2.0, 1.0, 0.5]), 0.0, (0.5,))
    assert rows[0]["stored_rank"] == rows[0]["recomputed_rank"] == 1
    assert rows[0]["stored_positive"] == rows[0]["recomputed_positive"] == 0
    assert rows[0]["stored_negative"] == rows[0]["recomputed_negative"] == 1


def test_changed_rank_does_not_invent_eigenvalues():
    blocks = np.array([np.diag([-2.0, 1e-6]), np.diag([0.5, -0.25])])
    saved = np.array([-2.0, 0.25e-6, 0.5, -0.25])
    row = compare_blocks(blocks, saved, 0.0, (3e-7,))[0]
    assert row["stored_rank"] == 3
    assert row["recomputed_rank"] == 4
    assert row["stored_positive"] == 1
    assert row["recomputed_positive"] == 2
    assert row["recomputed_negative"] == 2


@pytest.mark.parametrize("kind", ["offblock", "nonsymmetric", "zero"])
def test_unsafe_matrix_is_not_diagonalized(kind):
    a = np.eye(6, dtype=np.float32)
    if kind == "offblock":
        a[0, 1] = np.float32(1e-30)
    elif kind == "nonsymmetric":
        a[0, 3] = 1
    else:
        a[:] = 0
    result, cap = extract(a, 1, 3, np.zeros(6))
    assert result["block_status"] == kind


def test_unknown_layout_refuses_eigenvalues():
    a = np.eye(6, dtype=np.float32)
    doc = make_doc(a, 1, 3)
    raw = doc["layer.1"]["hessian"].raw
    marker = b"(" + b"J\x06\x00\x00\x00" + b"J\x01\x00\x00\x00" + b"t"
    assert marker in raw
    doc["layer.1"]["hessian"] = Encoded(
        raw.replace(
            marker, b"(" + b"J\x01\x00\x00\x00" + b"J\x06\x00\x00\x00" + b"t", 1
        )
    )
    capture = BlockCapture(1, 3)
    result = extract_stream(
        io.BytesIO(wire(doc)), 50, audit=True, block_capture=capture
    )
    assert result["block_status"] == "unknown_layout"
    with pytest.raises(ValueError, match="not eligible"):
        capture.eigenvalues()


def test_complete_bundle_membership_and_atomic_publication(tmp_path):
    import csv
    import gzip
    import hashlib
    import json
    import zlib
    from zipfile import ZipFile

    from lw_hesse.archive.block_precision import _evidence, publish, run
    from lw_hesse.archive.checkpoints import CORPUS

    d, m = 128, 2
    p = m * (d + 1)
    a = np.diag(np.linspace(-2, 2, p, dtype=np.float32))
    saved = np.linalg.eigvalsh(a)
    raw = wire(make_doc(a, d, m, saved))
    sha = hashlib.sha256(raw).hexdigest()
    crc = f"{zlib.crc32(raw):08x}"
    member = f"results/{CORPUS}/fixture/no/50-data.pkl"
    evidence = tmp_path / "data/evidence/checkpoints-rank-audit.csv"
    evidence.parent.mkdir(parents=True)
    evidence_rows = []
    for rel in (1e-7, 1e-6, 1e-5):
        evidence_rows.append(
            dict(
                dataset="fixture",
                variant="no",
                task="classification",
                step=50,
                member=member,
                member_sha256=sha,
                member_crc32=crc,
                d=d,
                m=m,
                p=p,
                layer1_role="hidden",
                affine_width_chain="1;128;2;1",
                atol=1e-10,
                rtol=rel,
                rank=int(
                    np.count_nonzero(
                        np.abs(saved) > 1e-10 + rel * np.max(np.abs(saved))
                    )
                ),
            )
        )
    with evidence.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(evidence_rows[0]))
        writer.writeheader()
        writer.writerows(evidence_rows)
    rec = dict(
        dataset="fixture",
        variant="no",
        task="classification",
        step=50,
        member=member,
        bytes=len(raw),
        crc32=crc,
    )
    bundle = tmp_path / "synthetic.zip"
    with ZipFile(bundle, "w") as z:
        z.writestr("selection.json", json.dumps([rec]))
        z.writestr("000.gz", gzip.compress(raw))
    assert len(_evidence(tmp_path)) == 1
    rows = run(tmp_path, [bundle])
    assert len(rows) == 3
    assert all(
        row["coverage"] == "true" and row["stored_rank"] == row["recomputed_rank"]
        for row in rows
    )
    output = tmp_path / "new.csv"
    publish(output, rows)
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        publish(output, rows)
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".new.csv.*"))
    with pytest.raises(ValueError, match="duplicate"):
        run(tmp_path, [bundle, bundle])
    with pytest.raises(ValueError, match="membership"):
        run(tmp_path, [])
    evidence_rows[0]["member_sha256"] = "f" * 64
    for row in evidence_rows:
        row["member_sha256"] = "f" * 64
    with evidence.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(evidence_rows[0]))
        writer.writeheader()
        writer.writerows(evidence_rows)
    with pytest.raises(ValueError, match="identity mismatch"):
        run(tmp_path, [bundle])


def test_memory_limit_and_other_triangle():
    capture = BlockCapture(5000, 2)

    class Reader:
        def skip(self, size):
            self.skipped = size

    reader = Reader()
    capture.consume(reader)
    assert capture.problem == "memory_limit"
    assert reader.skipped == capture.p**2 * 4
    a = np.eye(6, dtype=np.float32)
    a[5, 0] = np.float32(1e-30)
    result, _ = extract(a, 1, 3, np.zeros(6))
    assert result["block_status"] == "offblock"


def test_nonfinite_and_nonhidden_refuse_results():
    a = np.eye(6, dtype=np.float32)
    a[0, 3] = np.nan
    result, cap = extract(a, 1, 3, np.zeros(6))
    assert result["block_status"] == "nonfinite"
    with pytest.raises(ValueError):
        cap.eigenvalues()
    doc = make_doc(np.eye(6, dtype=np.float32), 1, 3)
    del doc["layer.2"]
    cap = BlockCapture(1, 3)
    result = extract_stream(Seekless(wire(doc)), 50, audit=True, block_capture=cap)
    assert result["block_status"] == "not_hidden"
    with pytest.raises(ValueError):
        cap.eigenvalues()


def test_symmetric_view_averages_both_triangles_and_refuses_large_skew():
    from lw_hesse.archive.block_precision import symmetric_view

    # In W-then-b order the two coordinates 0 and 3 belong to neuron 0.
    a = np.eye(6, dtype=np.float32)
    a[0, 3] = 3e-6
    meta, cap = extract(a, 1, 3, np.ones(6))
    assert meta["block_status"] == "nonsymmetric"
    status, skew, scale = symmetric_view(meta["block_status"], cap)
    assert status == "symmetric_part" and skew == a[0, 3] and scale == 1
    eig = np.linalg.eigvalsh((a.astype(float) + a.T) / 2)
    row = compare_blocks(cap.blocks, eig, 0, [0.999999], symmetric_part=True)[0]
    assert row["max_abs_eigen_error"] < 1e-12 and row["recomputed_rank"] == 1
    a[0, 3] = 0.01
    meta, cap = extract(a, 1, 3, np.ones(6))
    assert symmetric_view(meta["block_status"], cap)[0] == "skew_outside_tolerance"
    a[0, 1] = 1e-30
    meta, cap = extract(a, 1, 3, np.ones(6))
    assert symmetric_view(meta["block_status"], cap)[0] == "offblock"
