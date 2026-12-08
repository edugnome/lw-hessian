"""One deterministic CPU training run for a validation-selected width.

The Sequential model
passed to ``on_state(step, model, data)`` has affine layers at indices 0, 2, 4
and tanh activations at indices 1, 3.  The second hidden affine layer is
``model[2]``; its input is ``model[1](model[0](x))``.  Callbacks run after
updates 50 and 1000, when present, and must treat the model and data as read-only.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .protocol import batch_schedule, prepare_task


def _settings(p, task, width, seed):
    s = p.spec
    if task not in ("iris", "diabetes"):
        raise ValueError(f"unknown task {task}")
    if type(seed) is not int or seed not in s["search_seeds"] + s["measure_seeds"]:
        raise ValueError("seed is not in a declared pool")
    # A measured wide neighbour can be twice the largest search endpoint.
    limit = 2 * max(s["selection"]["widths"] + s["selection"]["extensions"])
    if type(width) is not int or not 1 <= width <= limit:
        raise ValueError("invalid width")
    t = s["training"]
    expected = {
        "profile": "w,max(1,floor(w/2))",
        "activation": "tanh",
        "output": "linear",
        "init": "xavier_uniform; zero_bias",
        "optimizer": "SGD",
        "batch_schedule": "PCG64(seed); shuffle train row positions per epoch; drop last short batch",
        "early_stopping": False,
        "normalization_layer": False,
        "dropout": False,
        "dtype": "float32",
        "deterministic_cpu": True,
    }
    if any(t.get(k) != v for k, v in expected.items()):
        raise ValueError("unsupported training protocol")
    loss, metric = (
        ("cross_entropy", "accuracy")
        if task == "iris"
        else ("mse_train_scaled_target", "r2_original_scale")
    )
    if (s["tasks"][task]["loss"], s["tasks"][task]["metric"]) != (loss, metric):
        raise ValueError("unsupported task loss or metric")
    if any(type(t[k]) is not int or t[k] < 1 for k in ("batch", "updates", "threads")):
        raise ValueError("invalid batch, updates or threads")
    if not (
        math.isfinite(t["lr"])
        and t["lr"] > 0
        and math.isfinite(t["momentum"])
        and 0 <= t["momentum"] < 1
    ):
        raise ValueError("invalid SGD settings")
    return t


def _finite(value, label):
    if not torch.isfinite(value).all().item():
        raise FloatingPointError(f"non-finite {label}")


def _prepare_tensors(data, task):
    # torch.tensor copies immutable NumPy data; from_numpy would alias it.
    x_train = torch.tensor(data.x_train, dtype=torch.float32, device="cpu")
    x_val = torch.tensor(data.x_val, dtype=torch.float32, device="cpu")
    target_dtype = torch.long if task == "iris" else torch.float32
    y_train = torch.tensor(data.y_train, dtype=target_dtype, device="cpu")

    _finite(x_train, "training inputs")
    _finite(x_val, "validation inputs")
    _finite(y_train, "training targets")
    if not np.isfinite(data.y_val).all():
        raise FloatingPointError("non-finite validation targets")
    return x_train, x_val, y_train


def _make_model(input_dim, width, task):
    output_dim = 3 if task == "iris" else 1
    model = nn.Sequential(
        nn.Linear(input_dim, width, device="cpu", dtype=torch.float32),
        nn.Tanh(),
        nn.Linear(width, max(1, width // 2), device="cpu", dtype=torch.float32),
        nn.Tanh(),
        nn.Linear(max(1, width // 2), output_dim, device="cpu", dtype=torch.float32),
    )

    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


def _train_updates(model, optimizer, schedule, x_train, y_train, task, data, on_state):
    for step, indices in enumerate(schedule, 1):
        index = torch.tensor(indices, dtype=torch.long, device="cpu")
        optimizer.zero_grad(set_to_none=True)
        output = model(x_train[index])
        _finite(output, "training output")

        loss = (
            F.cross_entropy(output, y_train[index])
            if task == "iris"
            else F.mse_loss(output.squeeze(-1), y_train[index])
        )
        _finite(loss, "loss")
        loss.backward()
        for param in model.parameters():
            _finite(param.grad, "gradient")

        optimizer.step()
        for param in model.parameters():
            _finite(param, "parameter")

        if on_state is not None and step in (50, 1000):
            on_state(step, model, data)


def _validation_score(model, x_val, data, task):
    # Validation never performs an optimizer update or changes model mode/state.
    with torch.no_grad():
        prediction = model(x_val)
        _finite(prediction, "validation prediction")
        if task == "iris":
            score = float(np.mean(prediction.argmax(dim=1).numpy() == data.y_val))
        else:
            pred = data.restore_target(
                prediction.squeeze(-1).numpy().astype(np.float64)
            )
            target = np.asarray(data.y_val, dtype=np.float64)
            denominator = np.sum((target - target.mean()) ** 2)
            if not np.isfinite(denominator) or denominator <= 0:
                raise ValueError("invalid validation target variance")
            score = float(1 - np.sum((target - pred) ** 2) / denominator)
    if not math.isfinite(score):
        raise FloatingPointError("non-finite validation score")
    return score


def train(p, task: str, width: int, seed: int, *, on_state=None) -> float:
    """Train once and return only the final validation score, maximized for both tasks."""
    t = _settings(p, task, width, seed)
    data = prepare_task(p, task)
    schedule = batch_schedule(len(data.x_train), seed, t["batch"], t["updates"])
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(t["threads"])
        torch.use_deterministic_algorithms(True)
        x_train, x_val, y_train = _prepare_tensors(data, task)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = _make_model(x_train.shape[1], width, task)
            optimizer = torch.optim.SGD(
                model.parameters(), lr=t["lr"], momentum=t["momentum"]
            )
            _train_updates(
                model, optimizer, schedule, x_train, y_train, task, data, on_state
            )

            return _validation_score(model, x_val, data, task)
    finally:
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)
        torch.set_num_threads(old_threads)
