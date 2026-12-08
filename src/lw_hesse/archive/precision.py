"""Secondary check on fixed small archival matrices; never replaces a published rank."""

import argparse
import csv
import io
import sys

import tomllib
from pathlib import Path

import numpy as np

from .reader import extract_stream
from .checkpoints import _Digest, read_bundle


def compare(matrix, saved, atol, rtols):
    a = np.asarray(matrix, dtype=np.float64)
    exact_numeric = np.linalg.eigvalsh((a + a.T) / 2)
    saved = np.sort(np.asarray(saved, dtype=np.float64))
    if (
        saved.shape != exact_numeric.shape
        or not np.isfinite(saved).all()
        or not np.isfinite(exact_numeric).all()
    ):
        raise ValueError("invalid spectra")
    err = float(np.max(np.abs(exact_numeric - saved)))

    def count(spectrum, rel):
        cutoff = atol + rel * np.max(np.abs(spectrum))
        return int(np.count_nonzero(np.abs(spectrum) > cutoff))

    return [(rel, count(saved, rel), count(exact_numeric, rel), err) for rel in rtols]


def _evidence(root, cfg):
    with (root / "results/neuron-block-audit.csv").open() as f:
        records = list(csv.DictReader(f))
        kept = {r["member"]: r for r in records if r["matrix_check"] == "recomputed"}
        if len(records) != len({r["member"] for r in records}):
            raise ValueError("duplicate block status")
    with (root / "data/evidence/checkpoints-rank-audit.csv").open() as f:
        evidence = list(csv.DictReader(f))
    baseline = {(r["member"], float(r["rtol"])): int(r["rank"]) for r in evidence}
    eligible = {r["member"] for r in evidence if int(r["p"]) <= cfg["max_dense_params"]}
    if (
        eligible != kept.keys()
        or len(evidence) != len(baseline)
        or set(baseline)
        != {(r["member"], t) for r in records for t in cfg["rank_rtols"]}
    ):
        raise ValueError(
            "eligibility or threshold coverage differs from accepted evidence"
        )
    return kept, baseline


def _read_checked_matrix(rec, source, r):
    k = rec["member"]
    digest = _Digest(source, rec["bytes"])
    with io.BufferedReader(digest) as stream:
        data = extract_stream(stream, expected_step=rec["step"], audit=True)
        if stream.read(1):
            raise ValueError(f"trailing bytes: {k}")
    if (
        digest.sha.hexdigest() != r["member_sha256"]
        or digest.n != rec["bytes"]
        or f"{digest.crc:08x}" != r["member_crc32"]
    ):
        raise ValueError(f"identity mismatch: {k}")
    return data


def _comparison_rows(data, cfg, baseline, k, r):
    rows = []
    for rel, n, m, err in compare(
        data["hessian_matrix"],
        data["stored_eigenvalues"],
        cfg["rank_atol"],
        cfg["rank_rtols"],
    ):
        if n != baseline[k, rel]:
            raise ValueError(f"published rank differs: {k}/{rel}")
        rows.append(
            dict(
                dataset=r["dataset"],
                variant=r["variant"],
                step=r["step"],
                p=r["p"],
                member_sha256=r["member_sha256"],
                rtol=rel,
                stored_rank=n,
                recomputed_rank=m,
                max_abs_eigen_error=err,
            )
        )
    return rows


def run(root, bundles, *, config=None):
    root = Path(root)
    config = Path(config) if config is not None else root / "configs/width-study.toml"
    cfg = tomllib.loads(config.read_text())["archive"]
    kept, baseline = _evidence(root, cfg)
    seen, rows = set(), []
    for bundle in bundles:
        for rec, source in read_bundle(bundle):
            k = rec["member"]
            if k not in kept:
                continue
            if k in seen:
                raise ValueError(f"duplicate: {k}")
            seen.add(k)
            r = kept[k]
            data = _read_checked_matrix(rec, source, r)
            rows.extend(_comparison_rows(data, cfg, baseline, k, r))
    if seen != kept.keys() or not rows:
        raise ValueError("incomplete small-matrix coverage")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bundles", type=Path, nargs="+")
    a = ap.parse_args()
    rows = run(a.root, a.bundles)
    wr = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
