"""Data boundary for the validation-selected MLP controls; no training or spectra."""

import hashlib
import json
import sys
import tomllib
from dataclasses import dataclass
from importlib.metadata import version
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def arrays_sha(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        canonical = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
        h.update(json.dumps([canonical.dtype.str, canonical.shape]).encode() + b"\0")
        h.update(canonical.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Protocol:
    raw: bytes

    @property
    def spec(self) -> dict:
        return tomllib.loads(self.raw.decode("utf8"))


def packaged_protocol() -> Protocol:
    resource = files("lw_hesse").joinpath("config/width-study.toml")
    with as_file(resource) as path:
        return load_protocol(path)


def load_protocol(path: Path) -> Protocol:
    p = Protocol(path.read_bytes())
    s = p.spec
    for key, actual in [
        ("scikit_learn", version("scikit-learn")),
        ("numpy", np.__version__),
        ("python", f"{sys.version_info.major}.{sys.version_info.minor}"),
    ]:
        if s.get(key) != actual:
            raise ValueError(f"{key} version mismatch: {actual}")
    try:
        if s["version"] != 1 or set(s["tasks"]) != {"iris", "diabetes"}:
            raise ValueError("unknown protocol version or tasks")
        for task, metric, tol, strat in [
            ("iris", "accuracy", "1/n_val", True),
            ("diabetes", "r2_original_scale", 0.02, False),
        ]:
            t = s["tasks"][task]
            if (t["metric"], t["tolerance"], t["stratified"]) != (metric, tol, strat):
                raise ValueError(f"{task}: unknown metric, tolerance or stratification")
            for key in ("data_sha256", "split_sha256", "prepared_sha256"):
                if len(t.get(key, "")) != 64 or any(
                    c not in "0123456789abcdef" for c in t[key]
                ):
                    raise ValueError(f"{task}: invalid {key}")
        seeds = s["measure_seeds"] + s["search_seeds"]
        if (
            len(set(seeds)) != 6
            or len(s["measure_seeds"]) != 3
            or len(s["search_seeds"]) != 3
            or any(type(i) is not int or i < 0 for i in seeds)
        ):
            raise ValueError("invalid or overlapping seed pools")
    except KeyError as exc:
        raise ValueError(f"missing protocol field {exc}") from exc
    return p


def raw_task(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "iris":
        features, targets = load_iris(return_X_y=True)
    elif name == "diabetes":
        features, targets = load_diabetes(return_X_y=True, scaled=False)
    else:
        raise ValueError(f"unknown task {name}")

    if not isinstance(features, np.ndarray) or not isinstance(targets, np.ndarray):
        raise TypeError(
            f"{name}: expected NumPy features and targets from scikit-learn"
        )
    return features, targets


def split_ids(y: np.ndarray, stratified: bool, seed: int) -> tuple[np.ndarray, ...]:
    ids = np.arange(len(y), dtype=np.int64)
    a, hold = train_test_split(
        ids, train_size=0.6, random_state=seed, stratify=y if stratified else None
    )
    b, c = train_test_split(
        hold, test_size=0.5, random_state=seed, stratify=y[hold] if stratified else None
    )
    return tuple(np.sort(i) for i in (a, b, c))


def probe_ids(train: np.ndarray, seed: int) -> np.ndarray:
    return np.random.Generator(np.random.PCG64(seed)).choice(
        train, size=8, replace=False
    )


@dataclass(frozen=True)
class Data:
    ids: tuple[np.ndarray, ...]  # raw train/val/test IDs. No test features or scores.
    probe: np.ndarray
    x_train: np.ndarray
    x_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray  # always original scale
    y_mean: float
    y_scale: float

    def restore_target(self, y: np.ndarray) -> np.ndarray:
        return y * self.y_scale + self.y_mean


def _immutable(a: np.ndarray) -> np.ndarray:
    # A non-writeable flag alone can be cleared on a NumPy-owned allocation.
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def prepared_sha(d: Data) -> str:
    return arrays_sha(
        *d.ids,
        d.probe,
        d.x_train,
        d.x_val,
        d.y_train,
        d.y_val,
        np.asarray([d.y_mean, d.y_scale], dtype=np.float64),
    )


def checked_probe(
    p: Protocol, task: str, data: Data, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Validate the instance *being consumed* and return its ordered raw IDs/features."""
    s = p.spec
    if type(count) is not int or count not in s["measurement"]["batches"]:
        raise ValueError("invalid probe prefix length")
    if prepared_sha(data) != s["tasks"][task]["prepared_sha256"]:
        raise ValueError(f"{task}: prepared data or probe mismatch")
    ids = data.probe[:count]
    pos = np.searchsorted(data.ids[0], ids)  # sorted train row IDs
    return _immutable(ids), _immutable(data.x_train[pos])


def preprocess(
    x: np.ndarray,
    y: np.ndarray,
    ids: tuple[np.ndarray, ...],
    probe,
    *,
    regression: bool,
) -> Data:
    a, b, c = ids
    if (
        len(x) != len(y)
        or not all(len(i) and i.ndim == 1 and i.dtype.kind in "iu" for i in ids)
        or not np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(x)))
    ):
        raise ValueError("split IDs do not partition the raw rows")
    if len(set(probe)) != len(probe) or not set(probe) <= set(a):
        raise ValueError("probe_ids are not distinct train IDs")
    mean, sd = x[a].mean(0), x[a].std(0)
    sd = np.where(sd == 0, 1.0, sd)
    ym, ys = (
        (float(y[a].mean()), float(y[a].std()) or 1.0) if regression else (0.0, 1.0)
    )
    return Data(
        tuple(_immutable(i) for i in ids),
        _immutable(np.asarray(probe)),
        _immutable((x[a] - mean) / sd),
        _immutable((x[b] - mean) / sd),
        _immutable((y[a] - ym) / ys if regression else y[a]),
        _immutable(y[b]),
        ym,
        ys,
    )


def prepare_task(protocol: Protocol, task: str) -> Data:
    s = protocol.spec
    t = s["tasks"][task]
    x, y = raw_task(task)
    ids = split_ids(y, t["stratified"], s["split_seed"])
    probe = probe_ids(ids[0], s["probe_seed"])
    for key, actual in [
        ("data_sha256", arrays_sha(x, y)),
        ("split_sha256", arrays_sha(*ids)),
        ("probe_ids", probe.tolist()),
    ]:
        if t[key] != actual:
            raise ValueError(f"{task}: {key} mismatch")
    d = preprocess(x, y, ids, probe, regression=task == "diabetes")
    if prepared_sha(d) != t["prepared_sha256"]:
        raise ValueError(f"{task}: prepared_sha256 mismatch")
    return d


def batch_schedule(n: int, seed: int, size: int, updates: int) -> np.ndarray:
    if not 0 < size <= n or updates < 1:
        raise ValueError("invalid training batch size or updates")
    gen = np.random.Generator(np.random.PCG64(seed))
    per_epoch = n // size
    chunks = [
        gen.permutation(n)[: size * per_epoch].reshape(-1, size)
        for _ in range((updates + per_epoch - 1) // per_epoch)
    ]
    return _immutable(np.concatenate(chunks)[:updates])
