import csv
import math

import pytest
import torch
import torch.nn.functional as F

from lw_hesse.hessian.operator import analytic_hessian, measure_block, spectrum
from lw_hesse.hessian.checks import write_checks

DTYPE = torch.float64
ATOL = 1e-10
RTOL = 1e-8
X = torch.tensor([[0.2, -0.4], [0.7, 0.1], [-0.3, 0.6]], dtype=DTYPE)
W = torch.tensor([[0.7, -0.2], [-0.4, 0.5]], dtype=DTYPE)
B = torch.tensor([0.3, -0.6], dtype=DTYPE)


def test_tanh_independent_autodiff_order_and_batch_scaling():
    result = measure_block(X, W, B, "tanh")
    theta = torch.cat((W.flatten(), B)).requires_grad_()

    def independent(t):
        return torch.tanh(X @ t[:4].reshape(2, 2).T + t[4:]).sum()

    expected = torch.autograd.functional.hessian(independent, theta)
    analytic = analytic_hessian(X, W, B, "tanh")
    torch.testing.assert_close(result.hessian, expected, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(result.hessian, analytic, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(result.hessian, result.hessian.T, atol=ATOL, rtol=RTOL)
    assert result.hessian.dtype == DTYPE
    assert (
        torch.linalg.eigvalsh(result.hessian).min()
        < 0
        < torch.linalg.eigvalsh(result.hessian).max()
    )
    doubled = measure_block(X.repeat((2, 1)), W, B, "tanh")
    torch.testing.assert_close(
        doubled.hessian, 2 * result.hessian, atol=ATOL, rtol=RTOL
    )
    torch.testing.assert_close(
        doubled.gradient, 2 * result.gradient, atol=ATOL, rtol=RTOL
    )
    assert result.spectral.rank == int(torch.linalg.matrix_rank(expected).item())


def test_directional_finite_difference_and_taylor():
    r = measure_block(X, W, B, "tanh")
    theta = torch.cat((W.flatten(), B))
    direction = torch.tensor([0.3, -0.1, 0.2, 0.4, -0.5, 0.6], dtype=DTYPE)
    direction /= direction.norm()

    def f(t):
        return torch.tanh(X @ t[:4].reshape(2, 2).T + t[4:]).sum()

    h = 1e-4
    quadratic = direction @ r.hessian @ direction
    difference = (
        f(theta + h * direction) - 2 * f(theta) + f(theta - h * direction)
    ) / h**2
    assert abs(quadratic) > 1e-3
    assert abs(difference - quadratic) < 1e-6
    step = 0.01
    actual = f(theta + step * direction) - f(theta)
    linear = step * (r.gradient @ direction)
    second = linear + 0.5 * step**2 * quadratic
    assert abs(actual - second) < abs(actual - linear)


@pytest.mark.parametrize("activation", ["linear", "relu", "leaky_relu"])
def test_piecewise_linear_zero_hessian_nonzero_gradient(activation):
    r = measure_block(X, W, B, activation)
    assert r.gradient.norm() > 0
    assert torch.count_nonzero(r.hessian) == 0
    assert r.spectral.status == "zero"
    assert r.spectral.condition is None and r.spectral.effective_condition is None
    assert r.spectral.participation_ratio is None
    torch.testing.assert_close(analytic_hessian(X, W, B, activation), r.hessian)


def test_nondifferentiable_is_not_zero_or_missing():
    with pytest.raises(ValueError, match="nondifferentiable"):
        measure_block(
            torch.zeros((1, 1), dtype=DTYPE),
            torch.ones((1, 1), dtype=DTYPE),
            torch.zeros(1, dtype=DTYPE),
            "relu",
        )
    with pytest.raises(ValueError, match="nondifferentiable"):
        analytic_hessian(
            torch.zeros((1, 1), dtype=DTYPE),
            torch.ones((1, 1), dtype=DTYPE),
            torch.zeros(1, dtype=DTYPE),
            "leaky_relu",
        )


def test_spectrum_status_thresholds_and_missing():
    regular = spectrum(torch.diag(torch.tensor([-4.0, 2.0], dtype=DTYPE)))
    assert regular.status == "regular" and regular.rank == 2 and regular.condition == 2
    assert regular.mathematical_status == "unknown"
    singular = spectrum(torch.diag(torch.tensor([-4.0, 0.0, 2.0], dtype=DTYPE)))
    assert (
        singular.status == "singular"
        and singular.rank == 2
        and singular.condition is None
    )
    assert singular.effective_condition == 2
    assert singular.participation_ratio == pytest.approx(1.8)
    assert singular.mathematical_status == "unknown"
    zero = spectrum(torch.zeros((2, 2), dtype=DTYPE))
    assert (
        zero.status == "zero" and zero.rank == 0 and zero.mathematical_status == "zero"
    )
    assert (
        zero.condition is None
        and zero.effective_condition is None
        and zero.participation_ratio is None
    )
    missing = spectrum(None)
    assert (
        missing.status == "missing"
        and missing.rank is None
        and missing.condition is None
    )
    assert missing.mathematical_status == "unknown"
    small = spectrum(
        torch.diag(torch.tensor([1.0, 1e-9], dtype=DTYPE)), atol=1e-8, rtol=0
    )
    assert (
        small.status == "singular"
        and small.rank == 1
        and small.mathematical_status == "unknown"
    )
    with pytest.raises(ValueError):
        spectrum(torch.tensor([[1.0, 2.0], [0.0, 1.0]], dtype=DTYPE))


def test_budget_skip_and_validation():
    r = measure_block(X, W, B, "tanh", max_params=5)
    assert r.hessian is None and r.spectral.status == "missing"
    assert r.spectral.rank is None and r.gradient is not None
    with pytest.raises(ValueError):
        measure_block(X, W, B, "tanh", max_params=-1)
    with pytest.raises(ValueError):
        measure_block(X, W, B, "sigmoid")
    with pytest.raises(ValueError):
        measure_block(X.float(), W, B, "tanh")


def test_local_not_loss_or_downstream():
    x = torch.tensor([[0.2, -0.4], [0.7, 0.1]], dtype=DTYPE)
    w = W[:1]
    b = B[:1]
    local = measure_block(x, w, b, "linear")
    t = torch.cat((w.flatten(), b)).requires_grad_()

    def loss(theta):
        output = F.linear(x, theta[:2].reshape(1, 2), theta[2:])
        return (output.square() / 2).sum()

    assert torch.linalg.norm(torch.autograd.functional.hessian(loss, t)) > 0
    assert torch.count_nonzero(local.hessian) == 0

    def with_head(theta, head):
        block = torch.tanh(F.linear(x, theta[:2].reshape(1, 2), theta[2:]))
        _ = head(block)
        return block.sum()

    one = torch.autograd.functional.hessian(
        lambda theta: with_head(theta, lambda z: z * 2), t
    )
    two = torch.autograd.functional.hessian(
        lambda theta: with_head(theta, lambda z: z.square()), t
    )
    torch.testing.assert_close(one, two, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(
        one, measure_block(x, w, b, "tanh").hessian, atol=ATOL, rtol=RTOL
    )


def test_checks_csv_has_measured_values_and_fails_on_violation(tmp_path, monkeypatch):
    path = tmp_path / "checks.csv"
    write_checks(path)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) >= 8
    assert set(rows[0]) == {
        "check",
        "reference",
        "measured",
        "abs_error",
        "tolerance",
        "status",
    }
    assert all(row["status"] == "pass" for row in rows)
    assert all(
        math.isfinite(float(row["abs_error"]))
        and float(row["abs_error"]) <= float(row["tolerance"])
        for row in rows
    )
    assert {"tanh_autodiff", "tanh_directional", "relu_zero", "tanh_taylor"} <= {
        row["check"] for row in rows
    }
    import lw_hesse.hessian.checks as checks

    original = checks.analytic_hessian
    monkeypatch.setattr(
        checks,
        "analytic_hessian",
        lambda *args, **kwargs: original(*args, **kwargs) + 1,
    )
    with pytest.raises(AssertionError, match="check"):
        checks.write_checks(path)
    with path.open(newline="") as stream:
        assert any(row["status"] == "fail" for row in csv.DictReader(stream))


def test_budget_guard_runs_before_dense_hessian(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("dense allocation attempted")

    monkeypatch.setattr(torch.autograd.functional, "hessian", forbidden)
    result = measure_block(X, W, B, "tanh", max_params=5)
    assert result.hessian is None and result.spectral.status == "missing"
    with pytest.raises(ValueError, match="exceeds"):
        analytic_hessian(X, W, B, "tanh", max_params=5)


def test_scalar_sum_and_parameter_gradient():
    result = measure_block(X, W, B, "tanh")
    theta = torch.cat((W.flatten(), B)).requires_grad_()
    value = torch.tanh(F.linear(X, theta[:4].reshape(2, 2), theta[4:])).sum()
    (expected_gradient,) = torch.autograd.grad(value, theta)
    torch.testing.assert_close(result.value, value, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(result.gradient, expected_gradient, atol=ATOL, rtol=RTOL)


def test_float32_preserves_dtype_and_tiny_nonzero_is_not_zero():
    result = measure_block(X.float(), W.float(), B.float(), "tanh")
    assert (
        result.value.dtype
        == result.gradient.dtype
        == result.hessian.dtype
        == torch.float32
    )
    tiny = spectrum(torch.eye(2, dtype=DTYPE) * 1e-15)
    assert tiny.status == "singular" and tiny.rank == 0
    assert tiny.mathematical_status == "unknown" and tiny.effective_condition is None


def test_kink_check_respects_identity_leaky_relu():
    result = measure_block(
        torch.zeros((1, 1), dtype=DTYPE),
        torch.ones((1, 1), dtype=DTYPE),
        torch.zeros(1, dtype=DTYPE),
        "leaky_relu",
        negative_slope=1.0,
    )
    assert result.spectral.status == "zero"


def test_participation_uses_entire_nonzero_spectrum_not_rank_threshold():
    values = torch.tensor([4.0, -2.0, 1.0], dtype=DTYPE)
    for scale in (1.0, 1e-16):
        s = spectrum(torch.diag(values * scale), atol=1.5, rtol=0)
        assert s.rank == (2 if scale == 1.0 else 0)
        assert s.participation_ratio == pytest.approx(49 / 21)


def test_rank_tolerance_cannot_make_asymmetric_matrix_symmetric():
    with pytest.raises(ValueError, match="symmetric"):
        spectrum(torch.tensor([[1.0, 0.5], [0.0, 2.0]], dtype=DTYPE), atol=1.0, rtol=0)
