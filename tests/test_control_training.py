import numpy as np
import pytest
import torch

from lw_hesse.controls.protocol import packaged_protocol
from lw_hesse.controls.protocol import (
    Protocol,
    batch_schedule,
    prepare_task,
)
from lw_hesse.controls.training import train


@pytest.fixture
def protocol():
    return packaged_protocol()


def shortened(p, updates):
    return Protocol(p.raw.replace(b"updates = 1000", f"updates = {updates}".encode()))


@pytest.mark.parametrize("task", ["iris", "diabetes"])
def test_repeatable_training_and_callbacks(protocol, task):
    p = shortened(protocol, 51)
    states = []

    def record(step, model, data):
        states.append((step, [v.detach().clone() for v in model.parameters()], data))
        assert model[0].out_features == 4
        assert isinstance(model[1], torch.nn.Tanh)
        assert model[2].out_features == 2
        assert isinstance(model[3], torch.nn.Tanh)
        assert isinstance(model[4], torch.nn.Linear)
        assert all(
            v.device.type == "cpu" and v.dtype == torch.float32
            for v in model.parameters()
        )

    first = train(p, task, 4, 11, on_state=record)
    first_states = states[:]
    states.clear()
    second = train(p, task, 4, 11, on_state=record)
    assert isinstance(first, float) and np.isfinite(first)
    assert first == second
    assert [s[0] for s in first_states] == [50]
    for a, b in zip(first_states[0][1], states[0][1], strict=True):
        assert torch.equal(a, b)
    assert not first_states[0][2].x_train.flags.writeable


@pytest.mark.parametrize("width", [0, -1, 1025, True, 1.5])
def test_reject_bad_width(protocol, width):
    with pytest.raises(ValueError):
        train(shortened(protocol, 1), "iris", width, 11)


@pytest.mark.parametrize("seed", [0, -1, True, 11.0])
def test_reject_bad_seed(protocol, seed):
    with pytest.raises(ValueError):
        train(shortened(protocol, 1), "iris", 4, seed)


def test_reject_bad_task_and_loss(protocol):
    with pytest.raises(ValueError):
        train(shortened(protocol, 1), "unknown", 4, 11)
    bad = Protocol(
        shortened(protocol, 1).raw.replace(b'loss = "cross_entropy"', b'loss = "mse"')
    )
    with pytest.raises(ValueError):
        train(bad, "iris", 4, 11)


def test_uses_checked_data_and_width_independent_schedule(protocol, monkeypatch):
    import lw_hesse.controls.training as training

    p = shortened(protocol, 2)
    real_data = prepare_task(p, "iris")
    schedules = []
    real_schedule = batch_schedule

    def schedule(*args):
        result = real_schedule(*args)
        schedules.append(result.copy())
        return result

    monkeypatch.setattr(training, "batch_schedule", schedule)
    monkeypatch.setattr(training, "prepare_task", lambda p, task: real_data)
    train(p, "iris", 2, 11)
    train(p, "iris", 4, 11)
    assert np.array_equal(schedules[0], schedules[1])
    assert not real_data.x_train.flags.writeable


def test_diabetes_score_uses_original_scale(protocol, monkeypatch):
    import lw_hesse.controls.training as training

    p = shortened(protocol, 1)
    data = prepare_task(p, "diabetes")
    model_holder = []
    original = torch.optim.SGD.step

    def capture(optimizer, *args, **kwargs):
        result = original(optimizer, *args, **kwargs)
        model_holder.append(
            [
                param.detach().clone()
                for group in optimizer.param_groups
                for param in group["params"]
            ]
        )
        return result

    monkeypatch.setattr(torch.optim.SGD, "step", capture)
    score = training.train(p, "diabetes", 2, 11)
    model = torch.nn.Sequential(
        torch.nn.Linear(data.x_train.shape[1], 2),
        torch.nn.Tanh(),
        torch.nn.Linear(2, 1),
        torch.nn.Tanh(),
        torch.nn.Linear(1, 1),
    )
    with torch.no_grad():
        for param, saved in zip(model.parameters(), model_holder[0], strict=True):
            param.copy_(saved)
        pred = model(torch.tensor(data.x_val, dtype=torch.float32)).squeeze(-1).numpy()
    pred = data.restore_target(pred.astype(np.float64))
    expected = 1 - np.sum((data.y_val - pred) ** 2) / np.sum(
        (data.y_val - data.y_val.mean()) ** 2
    )
    assert score == pytest.approx(expected, abs=1e-12)


def test_nonfinite_parameters_fail(protocol, monkeypatch):
    original = torch.optim.SGD.step

    def corrupt(optimizer, *args, **kwargs):
        result = original(optimizer, *args, **kwargs)
        with torch.no_grad():
            optimizer.param_groups[0]["params"][0].fill_(float("nan"))
        return result

    monkeypatch.setattr(torch.optim.SGD, "step", corrupt)
    with pytest.raises((ValueError, FloatingPointError)):
        train(shortened(protocol, 1), "iris", 2, 11)


@pytest.mark.parametrize("task", ["iris", "diabetes"])
def test_one_step_matches_declared_sgd_and_loss(protocol, task, monkeypatch):
    p = shortened(protocol, 1)
    data = prepare_task(p, task)
    saved = []
    original_step = torch.optim.SGD.step

    def capture(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        saved.extend(
            v.detach().clone() for g in optimizer.param_groups for v in g["params"]
        )
        return result

    monkeypatch.setattr(torch.optim.SGD, "step", capture)
    train(p, task, 4, 23)
    monkeypatch.setattr(torch.optim.SGD, "step", original_step)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        model = torch.nn.Sequential(
            torch.nn.Linear(data.x_train.shape[1], 4),
            torch.nn.Tanh(),
            torch.nn.Linear(4, 2),
            torch.nn.Tanh(),
            torch.nn.Linear(2, 3 if task == "iris" else 1),
        )
        for layer in model:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        index = batch_schedule(len(data.x_train), 23, 16, 1)[0].copy()
        x = torch.tensor(data.x_train[index], dtype=torch.float32)
        y = torch.tensor(
            data.y_train[index], dtype=torch.long if task == "iris" else torch.float32
        )
        output = model(x)
        loss = (
            torch.nn.functional.cross_entropy(output, y)
            if task == "iris"
            else torch.nn.functional.mse_loss(output.squeeze(-1), y)
        )
        loss.backward()
        optimizer.step()
    for actual, expected in zip(saved, model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_callback_is_post_update_and_does_not_trigger_validation(protocol, monkeypatch):
    p = shortened(protocol, 51)
    saved = []
    original = torch.optim.SGD.step

    def capture(optimizer, *args, **kwargs):
        result = original(optimizer, *args, **kwargs)
        if len(saved) == 49:
            saved.append(
                [
                    v.detach().clone()
                    for g in optimizer.param_groups
                    for v in g["params"]
                ]
            )
        else:
            saved.append(None)
        return result

    monkeypatch.setattr(torch.optim.SGD, "step", capture)
    observed = []

    def callback(step, model, data):
        assert step == 50 and len(saved) == 50
        assert torch.get_num_threads() == 1
        assert torch.are_deterministic_algorithms_enabled()
        observed.extend(v.detach().clone() for v in model.parameters())

    score = train(p, "iris", 4, 11, on_state=callback)
    assert len(saved) == 51
    for actual, expected in zip(observed, saved[49], strict=True):
        assert torch.equal(actual, expected)
    assert score == train(p, "iris", 4, 11)


def test_runtime_settings_and_rng_are_restored_after_failure(protocol):
    p = shortened(protocol, 50)
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    rng = torch.random.get_rng_state().clone()

    def fail(*args):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        train(p, "iris", 4, 101, on_state=fail)
    assert torch.get_num_threads() == old_threads
    assert torch.are_deterministic_algorithms_enabled() == old_deterministic
    assert torch.is_deterministic_algorithms_warn_only_enabled() == old_warn_only
    assert torch.equal(rng, torch.random.get_rng_state())


def test_real_data_hashes_are_checked_before_training(protocol):
    p = shortened(protocol, 1)
    bad = Protocol(
        p.raw.replace(
            protocol.spec["tasks"]["iris"]["prepared_sha256"].encode(), b"0" * 64
        )
    )
    with pytest.raises(ValueError, match="prepared_sha256"):
        train(bad, "iris", 4, 11)
