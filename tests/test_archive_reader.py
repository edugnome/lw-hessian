import io
import struct

import numpy as np
import pytest

from lw_hesse.archive.reader import extract_stream


def text(s):
    b = s.encode()
    return b"X" + struct.pack("<I", len(b)) + b


def integer(n):
    return b"J" + struct.pack("<i", n)


def value(obj):
    if obj is None:
        return b"N"
    if type(obj) is bool:
        return b"\x88" if obj else b"\x89"
    if isinstance(obj, str):
        return text(obj)
    if isinstance(obj, int):
        return integer(obj)
    if isinstance(obj, float):
        return b"G" + struct.pack(">d", obj)
    if isinstance(obj, dict):
        return b"}(" + b"".join(value(k) + value(v) for k, v in obj.items()) + b"u"
    if isinstance(obj, tuple):
        return b"(" + b"".join(value(x) for x in obj) + b"t"
    if isinstance(obj, bytes):
        return b"B" + struct.pack("<I", len(obj)) + obj
    raise TypeError(type(obj))


def storage(array, location="cpu"):
    array = np.asarray(array, dtype="<f4")
    header = (
        b"\x80\x02\x8a\x0a\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19."
        b"\x80\x02M\xe9\x03."
        + b"\x80\x02"
        + value(
            {
                "protocol_version": 1001,
                "little_endian": 1,
                "type_sizes": {"short": 2, "int": 4, "long": 4},
            }
        )
        + b"."
        + b"\x80\x02("
        + text("storage")
        + b"ctorch\nFloatStorage\n"
        + text("1")
        + text(location)
        + integer(array.size)
        + b"NtQ."
        + b"\x80\x02]"
        + text("1")
        + b"a."
        + struct.pack("<Q", array.size)
    )
    return header + array.tobytes()


def glob(module, name):
    return text(module) + text(name) + b"\x93"


def tensor(array, location="cpu"):
    a = np.asarray(array, dtype=np.float32)
    strides = tuple(s // a.itemsize for s in a.strides)
    return (
        glob("torch._utils", "_rebuild_tensor_v2")
        + b"("
        + glob("torch.storage", "_load_from_bytes")
        + value(storage(a, location))
        + b"\x85R"
        + integer(0)
        + value(a.shape)
        + value(strides)
        + b"\x89"
        + glob("collections", "OrderedDict")
        + b")RtR"
    )


class Encoded:
    def __init__(self, raw):
        self.raw = raw


def encode(obj):
    if isinstance(obj, Encoded):
        return obj.raw
    if isinstance(obj, dict):
        return b"}(" + b"".join(value(k) + encode(v) for k, v in obj.items()) + b"u"
    return value(obj)


def document(h=None, eig=None):
    if h is None:
        h = [[2, 0], [0, -1]]
    if eig is None:
        eig = [-1, 2]
    return {
        "layer.0": {"weights": Encoded(tensor([[1, 1]])), "bias": Encoded(tensor([1]))},
        "layer.1": {
            "weights": Encoded(tensor([[1]])),
            "bias": Encoded(tensor([1])),
            "hessian": Encoded(tensor(h)),
            "hessian_eigens": Encoded(tensor(eig)),
            "hessian_eigens_spectral": {"min": -1.0, "max": 2.0},
        },
        "iteration": 50,
    }


def wire(doc):
    return b"\x80\x04" + encode(doc) + b"."


class Seekless(io.BytesIO):
    def read(self, size=-1):
        assert 0 <= size <= 1024 * 1024
        return super().read(min(size, 711))

    def seek(self, *args):
        raise AssertionError("seek attempted")


def test_numerical_recomputation():
    result = extract_stream(Seekless(wire(document())), 50)
    assert result == {
        "step": 50,
        "weight_shapes": [[1, 2], [1, 1]],
        "layer1_role": "output",
        "hessian_dim": 2,
        "eigen_min": -1.0,
        "eigen_max": 2.0,
        "eigen_rms": pytest.approx(np.sqrt(2.5)),
        "trace_per_param": 0.5,
        "active_fraction": 1.0,
        "matrix_check": "recomputed",
        "max_eig_error": 0.0,
    }


def test_reject_unknown_reducer_and_mismatch():
    with pytest.raises(ValueError):
        extract_stream(
            Seekless(b"\x80\x04" + glob("os", "system") + value(("id",)) + b"R."), 50
        )
    doc = document(eig=[-1, 1])
    doc["layer.1"]["hessian_eigens_spectral"]["max"] = 1.0
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)


def test_stream_large_storage_without_materializing():
    doc = document()
    doc["layer.0"]["extra"] = Encoded(tensor(np.zeros(600_000, dtype=np.float32)))
    result = extract_stream(Seekless(wire(doc)), 50)
    assert result["matrix_check"] == "recomputed"


def test_missing_and_nonfinite_rejected():
    doc = document()
    del doc["layer.1"]["hessian_eigens"]
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)
    doc = document(eig=[-1, float("nan")])
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)


def test_large_hessian_reports_unchecked_and_hidden_role():
    dim = 258
    doc = document()
    doc["layer.0"] = {
        "weights": Encoded(tensor(np.zeros((257, 1)))),
        "bias": Encoded(tensor(np.zeros(257))),
    }
    doc["layer.1"] = {
        "weights": Encoded(tensor(np.zeros((1, 257)))),
        "bias": Encoded(tensor([0])),
        "hessian": Encoded(tensor(np.zeros((dim, dim)))),
        "hessian_eigens": Encoded(tensor(np.zeros(dim))),
        "hessian_eigens_spectral": {"min": 0.0, "max": 0.0},
    }
    doc["layer.2"] = {"weights": Encoded(tensor([[0]])), "bias": Encoded(tensor([0]))}
    result = extract_stream(Seekless(wire(doc)), 50)
    assert result["layer1_role"] == "hidden"
    assert result["hessian_dim"] == dim
    assert result["matrix_check"] == "shape_and_stored_spectrum"
    assert result["max_eig_error"] is None
    assert result["active_fraction"] == 0


def test_large_storage_memory_is_bounded():
    import tracemalloc

    doc = document()
    doc["layer.0"]["extra"] = Encoded(tensor(np.zeros(4_000_000, dtype=np.float32)))
    source = Seekless(wire(doc))
    tracemalloc.start()
    try:
        extract_stream(source, 50)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 6 * 1024 * 1024


def test_reject_invalid_metadata_and_stream():
    doc = document()
    doc["layer.1"]["hessian_eigens_spectral"]["min"] = 0.0
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)
    doc = document()
    doc["layer.1"]["bias"] = Encoded(tensor([0, 0]))
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(document())), 51)
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(document())[:-1]), 50)
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(document()) + b"x"), 50)


def test_invalid_frame_rejected():
    payload = encode(document()) + b"."
    malformed = b"\x80\x04\x95" + struct.pack("<Q", len(payload) + 1) + payload
    with pytest.raises(ValueError):
        extract_stream(Seekless(malformed), 50)


def test_cuda_metadata_and_numpy_scalar():
    doc = document()
    doc["layer.0"]["weights"] = Encoded(tensor([[1, 1]], location="cuda:0"))
    scalar = (
        glob("numpy.core.multiarray", "scalar")
        + glob("numpy", "dtype")
        + value(("f8", False, True))
        + b"R"
        + value((3, "<", None, None, None, -1, -1, 0))
        + b"b"
        + b"C\x08"
        + struct.pack("<d", 1.25)
        + b"\x86R"
    )
    doc["scores"] = {"AUC": Encoded(scalar)}
    assert extract_stream(Seekless(wire(doc)), 50)["eigen_max"] == 2


def test_bad_device_and_numpy_dtype_are_rejected():
    doc = document()
    doc["layer.0"]["weights"] = Encoded(tensor([[1, 1]], location="cuda:evil"))
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)
    doc = document()
    doc["scores"] = {
        "AUC": Encoded(glob("numpy", "dtype") + value(("O8", False, True)) + b"R")
    }
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)


def test_reducer_never_executes(tmp_path):
    import os
    import pickle

    target = tmp_path / "must-not-exist"

    class Payload:
        def __reduce__(self):
            return os.system, (f"touch {target}",)

    with pytest.raises(ValueError):
        extract_stream(Seekless(pickle.dumps(Payload(), protocol=4)), 50)
    assert not target.exists()


def test_invalid_numpy_state_and_nonfinite_hessian():
    doc = document()
    scalar = (
        glob("numpy.core.multiarray", "scalar")
        + glob("numpy", "dtype")
        + value(("f8", False, True))
        + b"R"
        + value((3, ">", None, None, None, -1, -1, 0))
        + b"b"
        + b"C\x08"
        + struct.pack("<d", 1.25)
        + b"\x86R"
    )
    doc["scores"] = {"AUC": Encoded(scalar)}
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)
    doc = document(h=[[float("nan"), 0], [0, -1]])
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)


def strided_tensor(raw, offset, shape, strides):
    return (
        glob("torch._utils", "_rebuild_tensor_v2")
        + b"("
        + glob("torch.storage", "_load_from_bytes")
        + value(storage(raw))
        + b"\x85R"
        + integer(offset)
        + value(shape)
        + value(strides)
        + b"\x89"
        + glob("collections", "OrderedDict")
        + b")RtR"
    )


def test_noncontiguous_tensor_metadata_and_bounds():
    doc = document()
    doc["layer.1"]["hessian"] = Encoded(
        strided_tensor([9, 2, 0, 9, 0, -1], 1, (2, 2), (3, 1))
    )
    doc["layer.1"]["hessian_eigens"] = Encoded(
        strided_tensor([-1, 99, 2], 0, (2,), (2,))
    )
    assert extract_stream(Seekless(wire(doc)), 50)["max_eig_error"] == 0
    doc["layer.1"]["hessian_eigens"] = Encoded(
        strided_tensor([-1, 99, 2], 0, (2,), (3,))
    )
    with pytest.raises(ValueError):
        extract_stream(Seekless(wire(doc)), 50)


def test_optional_audit_spectrum_and_matrix_preserve_default_contract():
    result = extract_stream(Seekless(wire(document())), 50, audit=True)
    assert result["stored_eigenvalues"].tolist() == [-1, 2]
    assert result["hessian_matrix"].tolist() == [[2, 0], [0, -1]]
