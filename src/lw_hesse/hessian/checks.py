"""Deterministic, small CPU float64 checks for the local output-sum Hessian."""

import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .operator import analytic_hessian, measure_block, spectrum


def _row(name, reference, measured, tolerance):
    reference, measured, tolerance = (
        float(reference),
        float(measured),
        float(tolerance),
    )
    error = abs(measured - reference)
    status = (
        "pass"
        if all(math.isfinite(v) for v in (reference, measured, error, tolerance))
        and error <= tolerance
        else "fail"
    )
    return dict(
        check=name,
        reference=reference,
        measured=measured,
        abs_error=error,
        tolerance=tolerance,
        status=status,
    )


def _max_abs(tensor):
    return tensor.abs().max().item()


def _example():
    x = torch.tensor([[0.2, -0.4], [0.7, 0.1], [-0.3, 0.6]], dtype=torch.float64)
    w = torch.tensor([[0.7, -0.2], [-0.4, 0.5]], dtype=torch.float64)
    b = torch.tensor([0.3, -0.6], dtype=torch.float64)
    return x, w, b


def _tanh_checks(x, w, b):
    theta = torch.cat((w.flatten(), b)).requires_grad_(True)

    def scalar(t):
        return torch.tanh(F.linear(x, t[:4].reshape(2, 2), t[4:])).sum()

    result = measure_block(x, w, b, "tanh")
    analytic = analytic_hessian(x, w, b, "tanh")
    independent = torch.autograd.functional.hessian(scalar, theta)

    yield _row("tanh_autodiff", 0, _max_abs(analytic - independent), 1e-10)
    yield _row("tanh_measured", 0, _max_abs(result.hessian - analytic), 1e-10)
    yield _row("tanh_symmetry", 0, _max_abs(result.hessian - result.hessian.T), 1e-10)
    yield _row("tanh_rank", 6, result.spectral.rank, 0)

    eigenvalues = result.spectral.eigenvalues
    yield _row(
        "tanh_both_signs",
        0,
        0 if eigenvalues.min() < -1e-3 and eigenvalues.max() > 1e-3 else 1,
        0,
    )

    twice = measure_block(x.repeat((2, 1)), w, b, "tanh")
    yield _row("batch_doubling", 0, _max_abs(twice.hessian - 2 * result.hessian), 1e-10)

    yield from _taylor_checks(scalar, theta, analytic, result)


def _taylor_checks(scalar, theta, analytic, result):
    direction = torch.tensor([0.3, -0.1, 0.2, 0.4, -0.5, 0.6], dtype=torch.float64)
    direction /= direction.norm()
    quadratic = (direction @ analytic @ direction).item()
    yield _row("tanh_direction_nondegenerate", 0, 0 if abs(quadratic) > 1e-3 else 1, 0)

    h = 1e-4
    finite_difference = (
        (
            scalar(theta + h * direction)
            - 2 * scalar(theta)
            + scalar(theta - h * direction)
        )
        / h**2
    ).item()
    yield _row("tanh_directional", quadratic, finite_difference, 1e-6)

    step = 0.01
    actual = (scalar(theta + step * direction) - scalar(theta)).item()
    linear = (step * (result.gradient @ direction)).item()
    quadratic_approx = linear + 0.5 * step**2 * quadratic
    linear_error = abs(actual - linear)
    quadratic_error = abs(actual - quadratic_approx)
    # Negative difference means the quadratic approximation is closer.
    yield _row("tanh_taylor", 0, max(0.0, quadratic_error - linear_error), 0)
    yield _row("tanh_taylor_linear_residual", actual, linear, 1e-4)
    yield _row("tanh_taylor_quadratic_residual", actual, quadratic_approx, 1e-6)


def _piecewise_checks(x, w, b):
    relu = measure_block(x, w, b, "relu")
    yield _row("relu_zero", 0, _max_abs(relu.hessian), 0)
    yield _row(
        "relu_gradient_nonzero", 0, 0 if relu.gradient.norm().item() > 0 else 1, 0
    )
    yield _row("linear_zero", 0, _max_abs(measure_block(x, w, b, "linear").hessian), 0)
    yield _row(
        "leaky_relu_zero", 0, _max_abs(measure_block(x, w, b, "leaky_relu").hessian), 0
    )


def _spectrum_checks():
    known = spectrum(torch.diag(torch.tensor([-4.0, 0.0, 2.0], dtype=torch.float64)))
    yield _row("spectrum_rank", 2, known.rank, 0)
    yield _row("spectrum_effective_condition", 2, known.effective_condition, 1e-12)
    yield _row("spectrum_participation_ratio", 1.8, known.participation_ratio, 1e-12)


def write_checks(path: Path) -> None:
    """Write every comparison before reporting any failure."""
    example = _example()
    rows = [*_tanh_checks(*example), *_piecewise_checks(*example), *_spectrum_checks()]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "check",
                "reference",
                "measured",
                "abs_error",
                "tolerance",
                "status",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)

    failures = [row["check"] for row in rows if row["status"] == "fail"]
    if failures:
        raise AssertionError("operator checks failed: " + ", ".join(failures))
