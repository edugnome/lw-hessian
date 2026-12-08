"""Measure neuron blocks assuming row-major weights followed by biases."""

import argparse
import csv
import io
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from .reader import extract_stream
from .checkpoints import CORPUS, MAX_MEMBER, VARIANTS, _Digest, read_bundle
from .audit import ranks


class BlockCapture:
    """Consume a candidate storage before its tensor metadata becomes available."""

    def __init__(self, d, m):
        if type(d) is not int or type(m) is not int or min(d, m) <= 0:
            raise ValueError("invalid dimensions")
        self.d, self.m = d, m
        self.p = m * (d + 1)
        self.blocks = None
        self.candidates = 0
        self.token = object()
        self.problem = None
        self.validated = False

    def matches(self, dtype, count):
        return dtype == np.dtype("<f4") and count == self.p * self.p

    def consume(self, reader):
        self.candidates += 1
        if self.candidates != 1:
            reader.skip(self.p * self.p * 4)
            self.problem = "ambiguous_storage"
            return object()
        # One neuron would itself be the entire p-by-p matrix.
        if self.m == 1:
            reader.skip(self.p * self.p * 4)
            self.problem = "single_block"
            return self.token
        # Reserve room for the largest float64 block and eigensolver workspace.
        required = self.m * (self.d + 1) ** 2 * 4 + 3 * (self.d + 1) ** 2 * 8
        if required > 128 * 1024 * 1024:
            reader.skip(self.p * self.p * 4)
            self.problem = "memory_limit"
            return self.token
        self.blocks = np.empty((self.m, self.d + 1, self.d + 1), dtype=np.float32)
        offblock = nonfinite = nonzero = False
        p, d, m = self.p, self.d, self.m
        for i in range(p):
            row = np.frombuffer(reader.read(p * 4), dtype="<f4")
            group, local = divmod(i, d) if i < m * d else (i - m * d, d)
            indices = np.concatenate(
                (np.arange(group * d, (group + 1) * d), [m * d + group])
            )
            part = row[indices]
            self.blocks[group, local] = part
            nonfinite |= not bool(np.isfinite(row).all())
            nonzero |= bool(np.any(row != 0))
            # This checks every coordinate, including both triangles and all biases.
            offblock |= np.count_nonzero(row) != np.count_nonzero(part)
        if nonfinite:
            self.problem = "nonfinite"
        elif offblock:
            self.problem = "offblock"
        elif not nonzero:
            self.problem = "zero"
        elif not all(np.array_equal(b, b.T) for b in self.blocks):
            self.problem = "nonsymmetric"
        return self.token

    def status(self, h, shape, layer_count):
        self.validated = False
        if layer_count < 3:
            return "not_hidden"
        if shape != (self.m, self.d):
            return "dimension_mismatch"
        if (
            h.storage.capture is not self.token
            or h.storage.dtype != np.dtype("<f4")
            or h.storage.count != self.p**2
            or h.offset != 0
            or h.shape != (self.p, self.p)
            or h.strides != (self.p, 1)
        ):
            return "unknown_layout"
        if self.candidates != 1:
            return "ambiguous_storage"
        self.validated = self.problem is None
        return self.problem or "ok"

    def eigenvalues(self):
        if (
            not self.validated
            or self.problem
            or self.blocks is None
            or self.candidates != 1
        ):
            raise ValueError("blocks are not eligible for diagonalization")
        return np.concatenate(
            [np.linalg.eigvalsh(b.astype(np.float64)) for b in self.blocks]
        )


def symmetric_view(status, capture):
    # Same max-entry tolerance as the independent small-matrix check in archive_reader.
    # Reaching either status proves exact off-neuron zeros and validated tensor layout.
    if status not in ("ok", "nonsymmetric"):
        return status, None, None
    skew = scale = 0.0
    for block in capture.blocks:
        b = block.astype(np.float64)
        skew = max(skew, float(np.max(np.abs(b - b.T))))
        scale = max(scale, float(np.max(np.abs(b))))
    return (
        ("symmetric_part" if skew <= 1e-6 + 1e-5 * scale else "skew_outside_tolerance"),
        skew,
        scale,
    )


def compare_blocks(blocks, saved, atol, rtols, *, symmetric_part=False):
    # Independent scale per spectrum, matching the existing precision diagnostic.
    def solve(block):
        b = block.astype(np.float64)
        return np.linalg.eigvalsh((b + b.T) * 0.5 if symmetric_part else b)

    eigen = np.concatenate([solve(b) for b in blocks])
    saved = np.sort(np.asarray(saved, dtype=np.float64))
    eigen.sort()
    if (
        saved.shape != eigen.shape
        or not np.isfinite(saved).all()
        or not np.isfinite(eigen).all()
    ):
        raise ValueError("invalid spectra")
    error = float(np.max(np.abs(saved - eigen)))
    sr, rr = ranks(saved, atol, rtols), ranks(eigen, atol, rtols)
    result = []
    for rel, stored_rank, recomputed_rank in zip(rtols, sr, rr):
        saved_cut = atol + rel * float(np.max(np.abs(saved)))
        eigen_cut = atol + rel * float(np.max(np.abs(eigen)))
        result.append(
            dict(
                rtol=rel,
                stored_rank=stored_rank,
                recomputed_rank=recomputed_rank,
                stored_positive=int(np.count_nonzero(saved > saved_cut)),
                stored_negative=int(np.count_nonzero(saved < -saved_cut)),
                recomputed_positive=int(np.count_nonzero(eigen > eigen_cut)),
                recomputed_negative=int(np.count_nonzero(eigen < -eigen_cut)),
                max_abs_eigen_error=error,
            )
        )
    return result


def _evidence(root):
    path = root / "data/evidence/checkpoints-rank-audit.csv"
    states = {}
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["variant"], int(row["step"]))
            member = f"results/{CORPUS}/{key[0]}/{key[1]}/{key[2]}-data.pkl"
            if (
                key[1] not in VARIANTS
                or key[2] not in (50, 100)
                or row["member"] != member
                or row["layer1_role"] != "hidden"
                or not re.fullmatch("[0-9a-f]{64}", row["member_sha256"])
                or not re.fullmatch("[0-9a-f]{8}", row["member_crc32"])
            ):
                raise ValueError(f"invalid evidence identity: {key}")
            d, m, p = int(row["d"]), int(row["m"]), int(row["p"])
            if min(d, m) <= 0 or p != m * (d + 1):
                raise ValueError(f"invalid evidence dimensions: {key}")
            rel, rank = float(row["rtol"]), int(row["rank"])
            if (
                float(row["atol"]) != 1e-10
                or rel not in (1e-7, 1e-6, 1e-5)
                or not 0 <= rank <= p
            ):
                raise ValueError(f"invalid evidence rank: {key}")
            fields = (
                "member",
                "member_sha256",
                "member_crc32",
                "d",
                "m",
                "p",
                "task",
                "layer1_role",
                "affine_width_chain",
            )
            state = states.setdefault(key, {"row": row, "ranks": {}})
            if any(state["row"][x] != row[x] for x in fields) or rel in state["ranks"]:
                raise ValueError(f"conflicting evidence: {key}")
            state["ranks"][rel] = rank
    if not states or any(
        set(s["ranks"]) != {1e-7, 1e-6, 1e-5} for s in states.values()
    ):
        raise ValueError("incomplete evidence")
    return states


def _read_checked_state(rec, source, key, states, targets):
    expected = states[key]["row"]
    if (
        rec["member"] != expected["member"]
        or rec["task"] != expected["task"]
        or rec["crc32"] != expected["member_crc32"]
        or type(rec["bytes"]) is not int
        or not 0 < rec["bytes"] <= MAX_MEMBER
    ):
        raise ValueError(f"record metadata mismatch: {key}")
    digest = _Digest(source, rec["bytes"])
    capture = None
    with io.BufferedReader(digest, buffer_size=65536) as stream:
        if key in targets:
            capture = BlockCapture(int(expected["d"]), int(expected["m"]))
            metrics = extract_stream(
                stream, expected_step=key[2], audit=True, block_capture=capture
            )
        else:
            while stream.read(1024 * 1024):
                pass
        if (
            stream.read(1)
            or digest.n != rec["bytes"]
            or f"{digest.crc:08x}" != expected["member_crc32"]
            or digest.sha.hexdigest() != expected["member_sha256"]
        ):
            raise ValueError(f"identity mismatch: {key}")
    return expected, capture, metrics if capture is not None else None


def _comparison_rows(key, expected, capture, metrics, states, rtols, symmetric_part):
    rows = []
    shapes = metrics["weight_shapes"]
    chain = ";".join(map(str, [shapes[0][1], *(x[0] for x in shapes)]))
    if (
        metrics["layer1_role"] != "hidden"
        or metrics["hessian_dim"] != int(expected["p"])
        or chain != expected["affine_width_chain"]
    ):
        raise ValueError(f"architecture mismatch: {key}")
    stored = ranks(metrics["stored_eigenvalues"], 1e-10, rtols)
    if any(states[key]["ranks"][r] != n for r, n in zip(rtols, stored)):
        raise ValueError(f"stored rank mismatch: {key}")
    status = metrics["block_status"]
    extra = {}
    if symmetric_part:
        original = status
        status, skew, scale = symmetric_view(status, capture)
        extra = dict(
            matrix_object="(H+H.T)/2",
            raw_status=original,
            max_abs_skew=skew,
            max_abs_entry=scale,
        )
    available = status in ("ok", "symmetric_part")
    if available:
        comparisons = compare_blocks(
            capture.blocks,
            metrics["stored_eigenvalues"],
            1e-10,
            rtols,
            symmetric_part=symmetric_part,
        )
    else:
        values = metrics["stored_eigenvalues"]
        scale = float(np.max(np.abs(values)))
        comparisons = [
            dict(
                rtol=r,
                stored_rank=n,
                recomputed_rank="",
                stored_positive=int(np.count_nonzero(values > 1e-10 + r * scale)),
                stored_negative=int(np.count_nonzero(values < -(1e-10 + r * scale))),
                recomputed_positive="",
                recomputed_negative="",
                max_abs_eigen_error="",
            )
            for r, n in zip(rtols, stored)
        ]
    for comp in comparisons:
        rows.append(
            dict(
                dataset=key[0],
                variant=key[1],
                step=key[2],
                member=expected["member"],
                member_sha256=expected["member_sha256"],
                member_crc32=expected["member_crc32"],
                d=expected["d"],
                m=expected["m"],
                p=expected["p"],
                coordinate_order="assumed W then b",
                status=status,
                coverage="true" if available else "false",
                **extra,
                atol=1e-10,
                **comp,
            )
        )
    return rows


def run(root, bundles, *, symmetric_part=False):
    states = _evidence(Path(root))
    targets = {k for k, v in states.items() if int(v["row"]["p"]) > 256}
    if not targets:
        raise ValueError("no large states in evidence")
    seen, rows = set(), []
    rtols = (1e-7, 1e-6, 1e-5)
    for bundle in bundles:
        for rec, source in read_bundle(Path(bundle)):
            key = (rec["dataset"], rec["variant"], rec["step"])
            if key not in states or key in seen:
                raise ValueError(f"unaccepted or duplicate record: {key}")
            seen.add(key)
            expected, capture, metrics = _read_checked_state(
                rec, source, key, states, targets
            )
            if capture is not None:
                rows.extend(
                    _comparison_rows(
                        key, expected, capture, metrics, states, rtols, symmetric_part
                    )
                )
    if seen != set(states):
        raise ValueError(
            f"incomplete accepted membership: {len(set(states) - seen)} missing"
        )
    return sorted(
        rows, key=lambda x: (x["dataset"], x["variant"], x["step"], x["rtol"])
    )


def publish(output, rows):
    output = Path(output)
    if not rows:
        raise ValueError("empty result")
    # Hard-link publication is atomic and fails if the destination exists.
    fd, name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.link(name, output)
    finally:
        os.unlink(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--symmetric-part",
        action="store_true",
        help="diagonalize the symmetric part when the matrix passes the symmetry tolerance",
    )
    args = parser.parse_args()
    publish(
        args.output, run(args.root, args.bundle, symmetric_part=args.symmetric_part)
    )


if __name__ == "__main__":
    main()
