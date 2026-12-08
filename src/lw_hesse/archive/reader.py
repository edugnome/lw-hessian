"""Read the supported Torch checkpoint format without executing pickle code.

Input is an already authenticated, decompressed, single protocol-4 pickle. This
is a deliberately closed dialect, not a general-purpose pickle implementation.
"""

import math
import re
import struct
from dataclasses import dataclass

import numpy as np


_CHUNK = 1024 * 1024
_MARK = object()
_GLOBALS = {
    ("torch.storage", "_load_from_bytes"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("collections", "OrderedDict"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy", "dtype"),
}
_DTYPES = {
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("i1"),
    "ByteStorage": np.dtype("u1"),
    "BoolStorage": np.dtype("?"),
}


@dataclass(frozen=True)
class _Symbol:
    module: str
    name: str


@dataclass(frozen=True)
class _Persistent:
    fields: tuple


@dataclass
class _NumpyDtype:
    built: bool = False


@dataclass(frozen=True)
class _Storage:
    dtype: np.dtype
    count: int
    data: bytes | None
    header: dict
    key: str
    location: str
    capture: object = None


@dataclass(frozen=True)
class _Tensor:
    storage: _Storage
    offset: int
    shape: tuple
    strides: tuple

    def array(self):
        if self.storage.data is None:
            raise ValueError("required tensor storage was too large to retain")
        dtype = self.storage.dtype
        return np.ndarray(
            self.shape,
            dtype=dtype,
            buffer=self.storage.data,
            offset=self.offset * dtype.itemsize,
            strides=tuple(x * dtype.itemsize for x in self.strides),
        )


class _Reader:
    def __init__(self, stream, remaining=None, capture=None):
        self.stream = stream
        self.capture = (
            capture if capture is not None else getattr(stream, "capture", None)
        )
        self.remaining = remaining
        self.frame_remaining = 0
        self.opcode_in_frame = False

    def read(self, size):
        if size < 0 or (self.remaining is not None and size > self.remaining):
            raise ValueError("truncated storage")
        if (self.opcode_in_frame and not self.frame_remaining and size) or (
            self.frame_remaining and size > self.frame_remaining
        ):
            raise ValueError("pickle opcode crosses frame boundary")
        chunks = []
        left = size
        while left:
            part = self.stream.read(min(left, _CHUNK))
            if not isinstance(part, bytes) or not part or len(part) > min(left, _CHUNK):
                raise ValueError("truncated or invalid stream")
            chunks.append(part)
            left -= len(part)
        if self.remaining is not None:
            self.remaining -= size
        if self.frame_remaining:
            self.frame_remaining -= size
        return b"".join(chunks)

    def skip(self, size):
        while size:
            n = min(size, _CHUNK)
            self.read(n)
            size -= n

    def line(self):
        result = bytearray()
        while len(result) < 1024:
            ch = self.read(1)
            if ch == b"\n":
                return bytes(result).decode("ascii")
            result += ch
        raise ValueError("oversized global name")


def _storage(reader, length):
    # The nested pickle contains metadata only; raw storage follows its STOPs.
    sub = _Reader(reader, length)
    magic = _decode(sub, 2, nested=True)
    version = _decode(sub, 2, nested=True)
    info = _decode(sub, 2, nested=True)
    persistent = _decode(sub, 2, nested=True)
    keys = _decode(sub, 2, nested=True)
    if magic != 119547037146038801333356 or version != 1001:
        raise ValueError("invalid Torch storage header")
    if (
        not isinstance(info, dict)
        or info.get("protocol_version") != 1001
        or info.get("little_endian") != 1
    ):
        raise ValueError("unsupported storage byte order or version")
    sizes = info.get("type_sizes")
    if (
        type(sizes) is not dict
        or sizes.get("short") != 2
        or sizes.get("int") != 4
        or sizes.get("long") not in (4, 8)
    ):
        raise ValueError("unsupported storage type sizes")
    if not isinstance(persistent, _Persistent) or len(persistent.fields) != 6:
        raise ValueError("invalid storage persistent ID")
    kind, symbol, key, location, count, view = persistent.fields
    if (
        kind != "storage"
        or not isinstance(symbol, _Symbol)
        or symbol.module != "torch"
        or symbol.name not in _DTYPES
        or not isinstance(key, str)
        or not isinstance(location, str)
        or not re.fullmatch(r"cpu|cuda:[0-9]+", location)
        or type(count) is not int
        or count < 0
        or view is not None
        or keys != [key]
    ):
        raise ValueError("unsupported storage metadata")
    dtype = _DTYPES[symbol.name]
    actual_count = struct.unpack("<Q", sub.read(8))[0]
    size = count * dtype.itemsize
    if actual_count != count or sub.remaining != size:
        raise ValueError("storage size mismatch")
    captured = None
    if sub.capture is not None and sub.capture.matches(dtype, count):
        captured = sub.capture.consume(sub)
        data = None
    elif size <= _CHUNK:
        data = sub.read(size)
    else:
        sub.skip(size)
        data = None
    return _Storage(dtype, count, data, info, key, location, captured)


def _tensor(args):
    if not isinstance(args, tuple) or len(args) != 6:
        raise ValueError("invalid tensor reducer arguments")
    storage, offset, shape, strides, requires_grad, hooks = args
    if (
        not isinstance(storage, _Storage)
        or type(offset) is not int
        or offset < 0
        or not isinstance(shape, tuple)
        or not isinstance(strides, tuple)
        or len(shape) != len(strides)
        or len(shape) > 32
        or any(type(x) is not int or x < 0 for x in shape + strides)
        or type(requires_grad) is not bool
        or hooks != {}
    ):
        raise ValueError("invalid tensor metadata")
    if math.prod(shape):
        end = offset + sum((s - 1) * st for s, st in zip(shape, strides))
        if end >= storage.count:
            raise ValueError("tensor exceeds storage")
    elif offset > storage.count:
        raise ValueError("tensor offset exceeds storage")
    return _Tensor(storage, offset, shape, strides)


def _decode(reader, protocol, nested=False):
    stack = []
    memo = {}

    def pop_mark():
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] is _MARK:
                result = stack[i + 1 :]
                del stack[i:]
                return result
        raise ValueError("missing MARK")

    if reader.read(2) != bytes((0x80, protocol)):
        raise ValueError("unsupported pickle protocol")
    while True:
        in_frame = reader.frame_remaining > 0
        reader.opcode_in_frame = in_frame
        op = reader.read(1)
        if op == b".":
            if len(stack) != 1 or stack[0] is _MARK or reader.frame_remaining:
                raise ValueError("invalid pickle STOP")
            return stack[0]
        if op == b"\x95" and not nested:
            if in_frame:
                raise ValueError("nested pickle frame")
            reader.frame_remaining = struct.unpack("<Q", reader.read(8))[0]
        elif op == b"(":
            stack.append(_MARK)
        elif op in (b"K", b"M", b"J"):
            n, fmt = {b"K": (1, "<B"), b"M": (2, "<H"), b"J": (4, "<i")}[op]
            stack.append(struct.unpack(fmt, reader.read(n))[0])
        elif op == b"\x8a":
            size = reader.read(1)[0]
            stack.append(int.from_bytes(reader.read(size), "little", signed=True))
        elif op == b"G":
            stack.append(struct.unpack(">d", reader.read(8))[0])
        elif op in (b"\x8c", b"X", b"\x8d"):
            n = {b"\x8c": 1, b"X": 4, b"\x8d": 8}[op]
            size = int.from_bytes(reader.read(n), "little")
            if size > _CHUNK:
                raise ValueError("oversized string")
            stack.append(reader.read(size).decode("utf-8"))
        elif op in (b"B", b"C", b"\x8e") and not nested:
            n = {b"B": 4, b"C": 1, b"\x8e": 8}[op]
            size = int.from_bytes(reader.read(n), "little")
            if stack and stack[-1] == _Symbol("torch.storage", "_load_from_bytes"):
                stack.append(_storage(reader, size))
            elif size <= _CHUNK:
                stack.append(reader.read(size))
            else:
                reader.skip(size)
                stack.append(None)
        elif op in (b"}", b"]", b")", b"N", b"\x88", b"\x89"):
            stack.append(
                {
                    b"}": {},
                    b"]": [],
                    b")": (),
                    b"N": None,
                    b"\x88": True,
                    b"\x89": False,
                }[op]
            )
        elif op == b"\x94":
            memo[len(memo)] = stack[-1]
        elif op in (b"q", b"r") and nested:
            n = 1 if op == b"q" else 4
            memo[int.from_bytes(reader.read(n), "little")] = stack[-1]
        elif op in (b"h", b"j"):
            n = 1 if op == b"h" else 4
            stack.append(memo[int.from_bytes(reader.read(n), "little")])
        elif op in (b"\x85", b"\x86", b"\x87"):
            n = {b"\x85": 1, b"\x86": 2, b"\x87": 3}[op]
            if len(stack) < n:
                raise ValueError("invalid tuple")
            result = tuple(stack[-n:])
            del stack[-n:]
            stack.append(result)
        elif op == b"t":
            stack.append(tuple(pop_mark()))
        elif op == b"u":
            items = pop_mark()
            if len(items) % 2 or type(stack[-1]) is not dict:
                raise ValueError("invalid SETITEMS")
            for key, val in zip(items[::2], items[1::2]):
                if key in stack[-1]:
                    raise ValueError("duplicate key")
                stack[-1][key] = val
        elif op == b"s":
            val, key = stack.pop(), stack.pop()
            if type(stack[-1]) is not dict or key in stack[-1]:
                raise ValueError("invalid SETITEM")
            stack[-1][key] = val
        elif op == b"e":
            items = pop_mark()
            if type(stack[-1]) is not list:
                raise ValueError("invalid APPENDS")
            stack[-1].extend(items)
        elif op == b"a":
            val = stack.pop()
            if type(stack[-1]) is not list:
                raise ValueError("invalid APPEND")
            stack[-1].append(val)
        elif op == b"\x93" and not nested:
            name, module = stack.pop(), stack.pop()
            if (module, name) not in _GLOBALS:
                raise ValueError("unsupported global")
            stack.append(_Symbol(module, name))
        elif op == b"c" and nested:
            module, name = reader.line(), reader.line()
            if module != "torch" or name not in _DTYPES:
                raise ValueError("unsupported storage global")
            stack.append(_Symbol(module, name))
        elif op == b"Q" and nested:
            fields = stack.pop()
            if not isinstance(fields, tuple):
                raise ValueError("invalid persistent ID")
            stack.append(_Persistent(fields))
        elif op == b"b" and not nested:
            state = stack.pop()
            dtype = stack[-1]
            if (
                not isinstance(dtype, _NumpyDtype)
                or dtype.built
                or state != (3, "<", None, None, None, -1, -1, 0)
            ):
                raise ValueError("unsupported numpy dtype state")
            dtype.built = True
        elif op == b"R" and not nested:
            args, symbol = stack.pop(), stack.pop()
            if symbol == _Symbol("torch.storage", "_load_from_bytes"):
                if (
                    not isinstance(args, tuple)
                    or len(args) != 1
                    or not isinstance(args[0], _Storage)
                ):
                    raise ValueError("invalid storage reducer")
                result = args[0]
            elif symbol == _Symbol("torch._utils", "_rebuild_tensor_v2"):
                result = _tensor(args)
            elif symbol == _Symbol("torch._utils", "_rebuild_parameter"):
                if (
                    not isinstance(args, tuple)
                    or len(args) != 3
                    or not isinstance(args[0], _Tensor)
                    or type(args[1]) is not bool
                    or args[2] != {}
                ):
                    raise ValueError("invalid parameter reducer")
                result = args[0]
            elif symbol == _Symbol("collections", "OrderedDict") and args == ():
                result = {}
            elif symbol == _Symbol("numpy", "dtype") and args == ("f8", False, True):
                result = _NumpyDtype()
            elif symbol == _Symbol("numpy.core.multiarray", "scalar"):
                if (
                    not isinstance(args, tuple)
                    or len(args) != 2
                    or not isinstance(args[0], _NumpyDtype)
                    or not args[0].built
                    or type(args[1]) is not bytes
                    or len(args[1]) != 8
                ):
                    raise ValueError("unsupported numpy scalar")
                result = struct.unpack("<d", args[1])[0]
            else:
                raise ValueError("unsupported reducer")
            stack.append(result)
        else:
            raise ValueError("unsupported pickle opcode")


def _required_tensor(obj, label):
    if not isinstance(obj, _Tensor):
        raise ValueError(f"{label} must be a tensor")
    return obj


def _layer_chain(doc, expected_step):
    if (
        type(doc) is not dict
        or type(doc.get("iteration")) is not int
        or doc["iteration"] != expected_step
    ):
        raise ValueError("iteration mismatch")
    indices = sorted(
        int(m.group(1))
        for k in doc
        if isinstance(k, str) and (m := re.fullmatch(r"layer\.(0|[1-9][0-9]*)", k))
    )
    if len(indices) < 2 or indices != list(range(len(indices))):
        raise ValueError("invalid layer order")
    shapes = []
    for i in indices:
        layer = doc[f"layer.{i}"]
        if type(layer) is not dict:
            raise ValueError("invalid layer")
        w = _required_tensor(layer["weights"], "weights")
        b = _required_tensor(layer["bias"], "bias")
        if (
            len(w.shape) != 2
            or min(w.shape) <= 0
            or b.shape != (w.shape[0],)
            or w.storage.dtype.kind != "f"
            or b.storage.dtype.kind != "f"
            or (shapes and w.shape[1] != shapes[-1][0])
        ):
            raise ValueError("incompatible weight or bias shapes")
        shapes.append(w.shape)
    return shapes


def _stored_spectrum(doc, shapes):
    layer = doc["layer.1"]
    h = _required_tensor(layer["hessian"], "hessian")
    eig = _required_tensor(layer["hessian_eigens"], "hessian_eigens")
    dim = math.prod(shapes[1]) + shapes[1][0]
    if h.shape != (dim, dim) or eig.shape != (dim,):
        raise ValueError("incompatible Hessian or spectrum shape")
    if h.storage.dtype.kind != "f" or eig.storage.dtype.kind != "f":
        raise ValueError("Hessian and spectrum must be floating point")
    if dim * 8 > _CHUNK:
        raise ValueError("required spectrum is too large to retain")
    values = np.asarray(eig.array(), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite spectrum")
    low, high = float(np.min(values)), float(np.max(values))
    magnitude = float(np.max(np.abs(values)))
    tolerance = 1e-6 + 1e-5 * magnitude
    spectral = layer["hessian_eigens_spectral"]
    if type(spectral) is not dict:
        raise ValueError("invalid spectral metadata")
    for key, actual in (("min", low), ("max", high)):
        saved = spectral[key]
        if (
            type(saved) not in (int, float)
            or not math.isfinite(saved)
            or abs(saved - actual) > tolerance
        ):
            raise ValueError("spectral extrema mismatch")
    return h, dim, values, low, high, magnitude, tolerance


def _verify_dense_matrix(h, dim, values, tolerance, block_capture):
    matrix = None
    error = None
    status = "shape_and_stored_spectrum"
    if dim <= 256 and block_capture is None:
        matrix = np.asarray(h.array(), dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError("nonfinite Hessian")
        scale = float(np.max(np.abs(matrix)))
        if float(np.max(np.abs(matrix - matrix.T))) > 1e-6 + 1e-5 * scale:
            raise ValueError("Hessian is not symmetric")
        recomputed = np.linalg.eigvalsh((matrix + matrix.T) * 0.5)
        error = float(np.max(np.abs(np.sort(values) - recomputed)))
        if not math.isfinite(error) or error > tolerance:
            raise ValueError("Hessian spectrum mismatch")
        status = "recomputed"
    return matrix, status, error


def extract_stream(
    stream, expected_step: int, *, audit=False, block_capture=None
) -> dict:
    """Extract layer.1 spectral statistics from one seekless protocol-4 stream.

    Raises ValueError for malformed/unsupported data, missing fields or failed
    checks. Eigenvalue comparison uses absolute tolerance 1e-6 plus relative
    tolerance 1e-5 at the spectrum's maximum absolute magnitude.
    """
    try:
        if type(expected_step) is not int:
            raise ValueError("expected_step must be an integer")
        reader = _Reader(stream, capture=block_capture)
        doc = _decode(reader, 4)
        if stream.read(1) != b"":
            raise ValueError("trailing data after pickle")
        shapes = _layer_chain(doc, expected_step)
        h, dim, values, low, high, magnitude, tolerance = _stored_spectrum(doc, shapes)
        matrix, status, error = _verify_dense_matrix(
            h, dim, values, tolerance, block_capture
        )
        result = {
            "step": expected_step,
            "weight_shapes": [list(s) for s in shapes],
            "layer1_role": "output" if len(shapes) == 2 else "hidden",
            "hessian_dim": dim,
            "eigen_min": low,
            "eigen_max": high,
            "eigen_rms": float(magnitude * np.sqrt(np.mean((values / magnitude) ** 2)))
            if magnitude
            else 0.0,
            "trace_per_param": float(np.sum(values / dim)),
            "active_fraction": float(
                np.mean(np.abs(values) > 1e-10 + 1e-6 * magnitude)
            ),
            "matrix_check": status,
            "max_eig_error": error,
        }
        if audit:
            result["stored_eigenvalues"] = values
            result["hessian_matrix"] = matrix
        if block_capture is not None:
            result["block_status"] = block_capture.status(h, shapes[1], len(shapes))
        return result
    except (
        IndexError,
        KeyError,
        TypeError,
        UnicodeError,
        OverflowError,
        struct.error,
        np.linalg.LinAlgError,
    ) as exc:
        raise ValueError("malformed or incomplete archive record") from exc
