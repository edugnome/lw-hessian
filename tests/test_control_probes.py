import builtins
import io
import zipfile
from dataclasses import replace

import numpy as np
import pytest
import torch

from lw_hesse.controls.protocol import packaged_protocol
from lw_hesse.controls.protocol import checked_probe, prepare_task
from lw_hesse.controls.probes import read_probe, snapshot


@pytest.fixture
def case():
    p = packaged_protocol()
    data = prepare_task(p, "iris")
    with torch.random.fork_rng():
        torch.manual_seed(123)
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.Tanh(),
            torch.nn.Linear(4, 2),
            torch.nn.Tanh(),
            torch.nn.Linear(2, 3),
        )
    return p, data, model


def repack(arrays):
    out = io.BytesIO()
    np.savez(out, **arrays)
    return out.getvalue()


def arrays_from(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def test_snapshot_cast_before_forward_and_preserves_model(case):
    p, data, model = case
    model.train(False)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = [(v.detach().clone(), v.grad.clone()) for v in model.parameters()]
    rng = torch.random.get_rng_state().clone()
    raw = snapshot(p, "iris", 4, model, data)
    got = read_probe(raw, p, "iris", 4)
    assert set(got) == {"row_ids", "x", "w0", "b0", "z", "weight", "bias"}
    ids, x = checked_probe(p, "iris", data, 8)
    np.testing.assert_array_equal(got["row_ids"], ids)
    np.testing.assert_array_equal(got["x"], x)
    for key, parameter in [
        ("w0", model[0].weight),
        ("b0", model[0].bias),
        ("weight", model[2].weight),
        ("bias", model[2].bias),
    ]:
        assert got[key].dtype == np.float64
        np.testing.assert_array_equal(
            got[key], parameter.detach().numpy().astype(np.float64)
        )
    expected = np.tanh(x @ got["w0"].T + got["b0"])
    np.testing.assert_array_equal(got["z"], expected)
    float32_z = (
        torch.tanh(model[0](torch.tensor(x, dtype=torch.float32))).detach().numpy()
    )
    assert not np.array_equal(got["z"], float32_z.astype(np.float64))
    assert not model.training
    assert torch.equal(rng, torch.random.get_rng_state())
    for param, (value, grad) in zip(model.parameters(), before, strict=True):
        assert torch.equal(param, value) and torch.equal(param.grad, grad)


@pytest.mark.parametrize(
    "name,mutation",
    [
        ("row_ids", lambda a: a[::-1]),
        ("row_ids", lambda a: a.astype(np.int32)),
        ("x", lambda a: a[::-1]),
        ("x", lambda a: a + 1e-6),
        ("z", lambda a: a + 1e-6),
        ("z", lambda a: a[:, :-1]),
        ("weight", lambda a: a.T),
        ("bias", lambda a: np.full_like(a, np.nan)),
        ("w0", lambda a: a.astype(np.float32)),
        ("x", lambda a: a.astype(object)),
        ("weight", lambda a: a + 1e-12),
    ],
)
def test_reject_tampered_array(case, name, mutation):
    p, data, model = case
    arrays = arrays_from(snapshot(p, "iris", 4, model, data))
    arrays[name] = mutation(arrays[name])
    with pytest.raises(ValueError):
        read_probe(repack(arrays), p, "iris", 4)


def test_checked_data_and_model_boundaries(case):
    p, data, model = case
    bad_data = replace(data, x_train=data.x_train.copy())
    bad_data.x_train[0, 0] += 1
    with pytest.raises(ValueError):
        snapshot(p, "iris", 4, model, bad_data)
    with pytest.raises(ValueError):
        snapshot(p, "iris", 8, model, data)
    model[1] = torch.nn.ReLU()
    with pytest.raises(ValueError):
        snapshot(p, "iris", 4, model, data)


def test_archive_members_limits_and_identity(case):
    p, data, model = case
    raw = snapshot(p, "iris", 4, model, data)
    arrays = arrays_from(raw)
    for bad in [
        repack({**arrays, "target": np.zeros(8)}),
        repack({k: v for k, v in arrays.items() if k != "z"}),
        raw + b"x" * 200000,
        b"not a zip",
    ]:
        with pytest.raises(ValueError):
            read_probe(bad, p, "iris", 4)
    with pytest.raises(ValueError):
        read_probe(raw, p, "diabetes", 4)
    with pytest.raises(ValueError):
        read_probe(raw, p, "iris", 5)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        with zipfile.ZipFile(io.BytesIO(raw)) as source:
            for member in source.infolist():
                z.writestr(member.filename, source.read(member))
            with pytest.warns(UserWarning):
                z.writestr("x.npy", source.read("x.npy"))
    with pytest.raises(ValueError):
        read_probe(out.getvalue(), p, "iris", 4)


def test_read_and_import_do_not_require_torch(case, monkeypatch):
    p, data, model = case
    raw = snapshot(p, "iris", 4, model, data)
    original = builtins.__import__

    def without_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("torch must not be imported")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_torch)
    import importlib
    import lw_hesse.controls.probes as probes

    importlib.reload(probes)
    assert probes.read_probe(raw, p, "iris", 4)["z"].shape == (8, 4)


@pytest.mark.parametrize("task,width", [("iris", 1), ("diabetes", 7), ("iris", 1024)])
def test_valid_widths_and_tasks(task, width):
    p = packaged_protocol()
    data = prepare_task(p, task)
    features = data.x_train.shape[1]
    model = torch.nn.Sequential(
        torch.nn.Linear(features, width),
        torch.nn.Tanh(),
        torch.nn.Linear(width, max(1, width // 2)),
        torch.nn.Tanh(),
        torch.nn.Linear(max(1, width // 2), 3 if task == "iris" else 1),
    )
    raw = snapshot(p, task, width, model, data)
    actual = read_probe(raw, p, task, width)
    assert actual["z"].shape == (8, width)
    assert actual["weight"].shape == (max(1, width // 2), width)
    assert len(raw) < 5_000_000


def test_x_tamper_with_consistent_z_still_fails(case):
    p, data, model = case
    arrays = arrays_from(snapshot(p, "iris", 4, model, data))
    arrays["x"] = arrays["x"][::-1].copy()
    arrays["z"] = np.tanh(arrays["x"] @ arrays["w0"].T + arrays["b0"])
    with pytest.raises(ValueError, match="x"):
        read_probe(repack(arrays), p, "iris", 4)


def test_reject_large_uncompressed_archive_and_malformed_header(case):
    p, data, model = case
    raw = snapshot(p, "iris", 4, model, data)
    for replacement in (b"0" * 100_000, b"\x93NUMPY\x01\x00\xff\xff" + b"0" * 20):
        out = io.BytesIO()
        with (
            zipfile.ZipFile(io.BytesIO(raw)) as source,
            zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as target,
        ):
            for member in source.infolist():
                target.writestr(
                    member.filename,
                    replacement if member.filename == "x.npy" else source.read(member),
                )
        with pytest.raises(ValueError):
            read_probe(out.getvalue(), p, "iris", 4)


def test_invalid_model_dtype_and_nonfinite_parameters(case):
    p, data, model = case
    model[0].double()
    with pytest.raises(ValueError, match="float32"):
        snapshot(p, "iris", 4, model, data)
    model[0].float()
    with torch.no_grad():
        model[2].bias[0] = float("inf")
    with pytest.raises(ValueError, match="bias"):
        snapshot(p, "iris", 4, model, data)
