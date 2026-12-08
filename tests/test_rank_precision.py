import numpy as np
from lw_hesse.archive.precision import compare


def test_accepted_matrix_error_can_change_only_threshold_rank():
    a = np.diag([1.0, 2e-7, 0.0])
    saved = np.array([0.0, 0.9e-7, 1.0])
    out = compare(a, saved, 1e-10, [1e-7, 1e-6, 1e-5])
    assert [r[1:3] for r in out] == [(1, 2), (1, 1), (1, 1)]
    assert np.isclose(out[0][-1], 1.1e-7, atol=1e-18)


def test_precision_rejects_silently_removed_small_matrix(tmp_path):
    import pytest
    from lw_hesse.archive.precision import run
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    (tmp_path / "configs").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "data/evidence").mkdir(parents=True)
    (tmp_path / "configs/width-study.toml").write_bytes(
        (root / "tests/fixtures/archive.toml").read_bytes()
    )
    (tmp_path / "results/neuron-block-audit.csv").write_text("member,matrix_check,p\n")
    (tmp_path / "data/evidence/checkpoints-rank-audit.csv").write_text(
        "member,rtol,rank,p\nstate,1e-7,1,2\nstate,1e-6,1,2\nstate,1e-5,1,2\n"
    )
    with pytest.raises(ValueError, match="eligibility"):
        run(tmp_path, [])


def test_precision_rejects_trailing_unparsed_bytes(tmp_path, monkeypatch):
    import hashlib
    import io
    import zlib
    from pathlib import Path
    import pytest
    from lw_hesse.archive import precision as rank_precision

    (tmp_path / "configs").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "data/evidence").mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures/archive.toml"
    (tmp_path / "configs/width-study.toml").write_bytes(fixture.read_bytes())
    payload = b"AB"
    digest = hashlib.sha256(payload).hexdigest()
    crc = f"{zlib.crc32(payload):08x}"
    (tmp_path / "results/neuron-block-audit.csv").write_text(
        f"member,matrix_check,p,member_sha256,member_crc32,dataset,variant,step\nstate,recomputed,2,{digest},{crc},A,no,50\n"
    )
    (tmp_path / "data/evidence/checkpoints-rank-audit.csv").write_text(
        "member,rtol,rank,p\nstate,1e-7,2,2\nstate,1e-6,2,2\nstate,1e-5,2,2\n"
    )
    monkeypatch.setattr(
        rank_precision,
        "read_bundle",
        lambda _: [(dict(member="state", bytes=2, step=50), io.BytesIO(payload))],
    )

    def incomplete(stream, **kwargs):
        stream.read(1)
        return {"hessian_matrix": np.eye(2), "stored_eigenvalues": np.ones(2)}

    monkeypatch.setattr(rank_precision, "extract_stream", incomplete)
    with pytest.raises(ValueError, match="trailing"):
        rank_precision.run(tmp_path, ["synthetic"])


def test_small_precision_accepts_separate_protocol(tmp_path):
    import pytest
    from pathlib import Path
    from lw_hesse.archive.precision import run

    (tmp_path / "results").mkdir()
    (tmp_path / "data/evidence").mkdir(parents=True)
    (tmp_path / "results/neuron-block-audit.csv").write_text("member,matrix_check,p\n")
    (tmp_path / "data/evidence/checkpoints-rank-audit.csv").write_text(
        "member,rtol,rank,p\nstate,1e-7,1,2\nstate,1e-6,1,2\nstate,1e-5,1,2\n"
    )
    with pytest.raises(ValueError, match="eligibility"):
        run(tmp_path, [], config=Path(__file__).parent / "fixtures/archive.toml")
