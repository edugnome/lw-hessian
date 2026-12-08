"""Compact local Hessian results agree with the dense local Hessian."""

import pytest
import torch
from torch import nn


def model(activation, width=3, inputs=2):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(inputs, width), activation])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    return Net()


def test_smooth_block_spectrum_matches_dense():
    from lw_hesse.batch.compact import compact_local_hessians
    from lw_hesse.batch.dense import (
        compute_local_hessians_for_chunks,
    )

    torch.manual_seed(4)
    net = model(nn.Tanh())
    x = torch.randn(4, 2)
    compact = compact_local_hessians(net, x)[0]
    dense = compute_local_hessians_for_chunks(net, x)[0]
    assert compact["status"] == "computed"
    assert torch.allclose(
        torch.tensor(compact["eigenvalues"]), torch.linalg.eigvalsh(dense), atol=1e-6
    )
    assert compact["rank"] == int(torch.linalg.matrix_rank(dense))
    low, high = compact["eigenvalues"][0], compact["eigenvalues"][-1]
    assert compact["signed_extreme_ratio"] == pytest.approx(high / low)


def test_piecewise_zero_and_kink_are_distinguished():
    from lw_hesse.batch.compact import compact_local_hessians

    net = model(nn.ReLU())
    with torch.no_grad():
        net.layers[0].weight.fill_(1)
        net.layers[0].bias.fill_(1)
    x = torch.ones(2, 2)
    result = compact_local_hessians(net, x)[0]
    assert result["status"] == "structural_zero" and result["rank"] == 0
    with torch.no_grad():
        net.layers[0].bias.fill_(-2)
    result = compact_local_hessians(net, x)[0]
    assert result["status"] == "undefined_at_kink" and result["rank"] is None


def test_wide_layer_never_allocates_square_parameter_matrix(monkeypatch):
    from lw_hesse.batch.compact import compact_local_hessians

    net = model(nn.ReLU(), width=64, inputs=256)
    x = torch.randn(4, 256)
    orig = torch.zeros

    def bounded(*args, **kwargs):
        if len(args) >= 2 and args[0] == args[1] and args[0] > 1024:
            pytest.fail("parameter-square matrix allocated")
        return orig(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", bounded)
    result = compact_local_hessians(net, x)[0]
    assert result["parameter_count"] == 16448
    assert result["status"] == "structural_zero" and result["eigenvalues"] is None


def test_dense_recomputes_each_prefix_without_changing_forward_count():
    from lw_hesse.batch.dense import compute_local_hessians_for_chunks

    class CountLinear(nn.Linear):
        def __init__(self):
            super().__init__(1, 1)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x)

    layers = [CountLinear(), CountLinear(), CountLinear()]
    net = nn.Sequential(*layers)
    compute_local_hessians_for_chunks(net, torch.ones(2, 1))
    assert [layer.calls for layer in layers] == [3, 2, 1]


def test_dense_snapshot_keeps_eigenvalues_and_statistics_separate(tmp_path):
    import json
    from lw_hesse.batch.dense import compute_local_hessians_for_chunks
    from lw_hesse.batch.trainers import RegressionTrainer

    torch.manual_seed(8)
    net = nn.Sequential(nn.Linear(2, 2), nn.Tanh(), nn.Linear(2, 2), nn.Tanh())
    inputs = torch.tensor([[0.2, -0.3], [0.8, 0.5]])
    net(inputs).sum().backward()
    grads = {name: param.grad.clone() for name, param in net.named_parameters()}
    expected = torch.linalg.eigvalsh(compute_local_hessians_for_chunks(net, inputs)[1])
    trainer = RegressionTrainer(
        "Diabetes",
        batch_size=2,
        data_dir=tmp_path,
        output_dir=tmp_path,
        smoke=True,
        hessian="dense",
    )
    trainer.save_model_data(net, inputs, grads, {}, torch.tensor(1.0), str(tmp_path), 1)
    state = json.loads((tmp_path / "1-data.json").read_text())
    first, second = state["layer.0"], state["layer.1"]
    for key in (
        "hessian_statistics",
        "hessian_eigenvalues",
        "hessian_eigenvalue_statistics",
        "hessian_rank",
        "hessian_signed_extreme_ratio",
    ):
        assert first[key] == {}
    assert isinstance(first["hessian"], list)
    assert isinstance(second["hessian_eigenvalues"], list)
    assert torch.allclose(torch.tensor(second["hessian_eigenvalues"]), expected)
    assert second["hessian_signed_extreme_ratio"] == pytest.approx(
        (expected[-1] / expected[0]).item()
    )
    assert set(state["methodology"]) == {
        "profile",
        "regression_loss",
        "classification",
        "hessian_mode",
        "hessian",
        "hessian_signed_extreme_ratio",
        "first_layer_top_level_hessian_summary_fields",
    }
    stats = second["hessian_eigenvalue_statistics"]
    assert isinstance(stats, dict)
    assert stats["mean"] == pytest.approx(expected.mean().item())
    assert set(stats) == {
        "mean",
        "std",
        "min",
        "max",
        "skewness",
        "kurtosis",
        "histogram",
        "welch",
        "top_peaks",
    }


def test_signed_extreme_ratio_keeps_eigenvalue_sign():
    from lw_hesse.batch.metrics.hessian import signed_extreme_ratio

    assert signed_extreme_ratio(torch.tensor([-4.0, 1.0, 2.0])).item() == -0.5
