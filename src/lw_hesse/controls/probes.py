"""Portable, verified inputs for the second hidden affine block.

The NPZ contains only ordered train row IDs, preprocessed inputs, the first
and second affine parameters, and first-hidden activations. Parameters are
copied from CPU float32 into float64 *before* evaluating the first layer.
State, step, activation and experiment provenance belong in the manifest.
Reading this module and its receipts does not require PyTorch.
"""

import io
import zipfile

import numpy as np

from .protocol import checked_probe, prepare_task


_FIELDS = frozenset({"row_ids", "x", "w0", "b0", "z", "weight", "bias"})
_HEADER_CAP = 4096
# Loose enough for floating-point BLAS implementations, far below operator tolerances.
_Z_ATOL = 1e-13
_Z_RTOL = 1e-13


def _context(p, task, width, data):
    if task not in ("iris", "diabetes"):
        raise ValueError(f"{task}: unknown probe task")
    selection = p.spec["selection"]
    limit = min(1024, 2 * max(selection["widths"] + selection["extensions"]))
    if type(width) is not int or not 1 <= width <= limit:
        raise ValueError(f"{task}: invalid probe width {width!r}")
    ids, x = checked_probe(p, task, data, 8)
    if ids.shape != (8,) or ids.dtype != np.dtype("int64"):
        raise ValueError(f"{task}: invalid probe row IDs")
    if x.ndim != 2 or x.shape[0] != 8 or not 1 <= x.shape[1] <= 1024:
        raise ValueError(f"{task}: invalid probe input shape")
    if x.dtype != np.dtype("float64") or not np.isfinite(x).all():
        raise ValueError(f"{task}: invalid prepared probe inputs")
    return ids, x


def _shapes(width, features):
    return {
        "row_ids": (8,),
        "x": (8, features),
        "w0": (width, features),
        "b0": (width,),
        "z": (8, width),
        "weight": (max(1, width // 2), width),
        "bias": (max(1, width // 2),),
    }


def _verify(arrays, ids, x, width, task):
    shapes = _shapes(width, x.shape[1])
    if set(arrays) != _FIELDS:
        raise ValueError(f"{task}: incorrect probe fields")
    for name, shape in shapes.items():
        a = arrays[name]
        dtype = np.dtype("int64" if name == "row_ids" else "float64")
        if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != dtype:
            raise ValueError(f"{task}: invalid {name} dtype or shape")
        if not np.isfinite(a).all():
            raise ValueError(f"{task}: non-finite {name}")
    if not np.array_equal(arrays["row_ids"], ids):
        raise ValueError(f"{task}: probe row_ids order mismatch")
    if not np.array_equal(arrays["x"], x):
        raise ValueError(f"{task}: probe x differs from prepared train rows")
    for name in ("w0", "b0", "weight", "bias"):
        with np.errstate(over="ignore", invalid="ignore"):
            restored = arrays[name].astype(np.float32).astype(np.float64)
        if not np.array_equal(arrays[name], restored):
            raise ValueError(f"{task}: {name} is not an exact float32 cast")
    with np.errstate(over="ignore", invalid="ignore"):
        preactivation = arrays["x"] @ arrays["w0"].T + arrays["b0"]
        expected = np.tanh(preactivation)
    if not np.isfinite(preactivation).all() or not np.allclose(
        arrays["z"], expected, atol=_Z_ATOL, rtol=_Z_RTOL
    ):
        raise ValueError(f"{task}: z does not match the first hidden layer")


def snapshot(p, task, width, model, data) -> bytes:
    """Capture the callback's checked training rows and both hidden affines."""
    # Torch is only required to capture a live trainer, never to read a receipt.
    import torch

    ids, x = _context(p, task, width, data)
    if type(model) is not torch.nn.Sequential or len(model) != 5:
        raise ValueError(f"{task}: unexpected model layout")

    first, second = model[0], model[2]
    if (
        type(first) is not torch.nn.Linear
        or type(second) is not torch.nn.Linear
        or type(model[1]) is not torch.nn.Tanh
        or type(model[3]) is not torch.nn.Tanh
        or type(model[4]) is not torch.nn.Linear
    ):
        raise ValueError(f"{task}: unexpected model layout")

    tensors = {
        "w0": first.weight,
        "b0": first.bias,
        "weight": second.weight,
        "bias": second.bias,
    }
    arrays = {"row_ids": ids.copy(), "x": x.copy()}
    for name, tensor in tensors.items():
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.float32
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
        ):
            raise ValueError(f"{task}: {name} must be CPU float32")
        arrays[name] = tensor.detach().numpy().astype(np.float64, copy=True)
    # Check dimensions before the matrix multiplication for a useful error.
    shapes = _shapes(width, x.shape[1])
    for name in tensors:
        if arrays[name].shape != shapes[name]:
            raise ValueError(f"{task}: invalid {name} shape")
    with np.errstate(over="ignore", invalid="ignore"):
        arrays["z"] = np.tanh(arrays["x"] @ arrays["w0"].T + arrays["b0"])
    _verify(arrays, ids, x, width, task)
    out = io.BytesIO()
    np.savez(out, **arrays)
    return out.getvalue()


def _read_archive(raw, shapes, task):
    # Each NPY header and all ZIP metadata have a small, explicit allowance.
    total_data = sum(np.prod(shape, dtype=np.int64) * 8 for shape in shapes.values())
    cap = int(total_data) + len(shapes) * (_HEADER_CAP + 1024)
    if len(raw) > cap:
        raise ValueError(f"{task}: probe archive exceeds size cap")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            if (
                len(entries) != len(_FIELDS)
                or {i.filename for i in entries} != {f"{n}.npy" for n in _FIELDS}
                or sum(i.file_size for i in entries) > cap
            ):
                raise ValueError(f"{task}: invalid probe archive members or size")
            for entry in entries:
                name = entry.filename[:-4]
                expected_bytes = int(np.prod(shapes[name], dtype=np.int64)) * 8
                if entry.file_size > expected_bytes + _HEADER_CAP:
                    raise ValueError(f"{task}: {name} exceeds size cap")
                with archive.open(entry) as member:
                    version = np.lib.format.read_magic(member)
                    if version == (1, 0):
                        reader = np.lib.format.read_array_header_1_0
                    elif version == (2, 0):
                        reader = np.lib.format.read_array_header_2_0
                    else:
                        raise ValueError(f"{task}: unsupported {name} NPY version")
                    shape, _, dtype = reader(member, max_header_size=_HEADER_CAP)
                    expected_dtype = np.dtype(
                        "int64" if name == "row_ids" else "float64"
                    )
                    if (
                        shape != shapes[name]
                        or dtype != expected_dtype
                        or member.tell() + expected_bytes != entry.file_size
                    ):
                        raise ValueError(f"{task}: invalid {name} NPY header")
        with np.load(
            io.BytesIO(raw), allow_pickle=False, max_header_size=_HEADER_CAP
        ) as npz:
            arrays = {name: npz[name] for name in _FIELDS}
    except (
        OSError,
        EOFError,
        ValueError,
        KeyError,
        TypeError,
        zipfile.BadZipFile,
    ) as exc:
        raise ValueError(f"{task}: invalid probe archive: {exc}") from exc
    return arrays


def read_probe(raw: bytes, p, task, width) -> dict[str, np.ndarray]:
    """Read a bounded numeric NPZ and verify it against the prepared train rows."""
    if not isinstance(raw, bytes):
        raise ValueError(f"{task}: probe must be bytes")
    if task not in ("iris", "diabetes"):
        raise ValueError(f"{task}: unknown probe task")
    ids, x = _context(p, task, width, prepare_task(p, task))
    shapes = _shapes(width, x.shape[1])
    arrays = _read_archive(raw, shapes, task)
    _verify(arrays, ids, x, width, task)
    return arrays
