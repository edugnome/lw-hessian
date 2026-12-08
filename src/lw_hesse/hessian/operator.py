"""Small fixed-input affine blocks and their output-sum Hessians.

The differentiated scalar is the sum over examples and output coordinates,
not a loss. Parameters are flattened in row-major weight order, then bias order.
Dense computation is deliberately limited to small blocks.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .spectrum import Spectrum, spectrum


@dataclass(frozen=True)
class BlockMeasurement:
    value: torch.Tensor
    gradient: torch.Tensor
    hessian: torch.Tensor | None
    spectral: Spectrum


def _validate(x, weight, bias, activation, negative_slope):
    if activation not in {"linear", "tanh", "relu", "leaky_relu"}:
        raise ValueError("unsupported activation")
    if not math.isfinite(negative_slope) or negative_slope < 0:
        raise ValueError("negative_slope must be finite and nonnegative")

    if x.ndim != 2 or weight.ndim != 2 or bias.ndim != 1:
        raise ValueError("expected x[batch, in], weight[out, in], bias[out]")
    if (
        x.shape[0] == 0
        or x.shape[1] == 0
        or weight.shape[0] == 0
        or x.shape[1] != weight.shape[1]
        or bias.shape[0] != weight.shape[0]
    ):
        raise ValueError("incompatible or empty block shapes")

    if (
        x.dtype not in (torch.float32, torch.float64)
        or x.dtype != weight.dtype
        or x.dtype != bias.dtype
        or x.device != weight.device
        or x.device != bias.device
    ):
        raise ValueError(
            "inputs and parameters must share float32 or float64 dtype and device"
        )
    if not all(bool(torch.isfinite(t).all()) for t in (x, weight, bias)):
        raise ValueError("inputs and parameters must be finite")

    z = F.linear(x, weight, bias)
    if (
        activation in {"relu", "leaky_relu"}
        and not (activation == "leaky_relu" and negative_slope == 1)
        and bool((z == 0).any())
    ):
        raise ValueError("activation is nondifferentiable at zero preactivation")


def _apply(z, activation, negative_slope):
    if activation == "tanh":
        return torch.tanh(z)
    if activation == "relu":
        return F.relu(z)
    if activation == "leaky_relu":
        return F.leaky_relu(z, negative_slope)
    return z


def _budget(max_params):
    if (
        isinstance(max_params, bool)
        or not isinstance(max_params, int)
        or max_params < 0
    ):
        raise ValueError("max_params must be a nonnegative integer")


def measure_block(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str,
    *,
    max_params: int = 256,
    atol: float = 1e-12,
    rtol: float = 1e-10,
    negative_slope: float = 0.01,
) -> BlockMeasurement:
    """Measure a fixed affine block; skip dense Hessian above ``max_params``.

    ``x`` and the supplied parameters are fixed snapshots. ReLU-family exact
    kinks raise ValueError rather than reporting an autodiff convention as a
    classical derivative. Close-to-kink perturbations require caller care.
    A budget skip still returns value and gradient, but no matrix, rank or
    spectrum. The allocation guard runs before constructing a dense Hessian.
    """
    _budget(max_params)
    _validate(x, weight, bias, activation, negative_slope)

    x = x.detach()
    nweight = weight.numel()
    theta = torch.cat((weight.detach().reshape(-1), bias.detach())).requires_grad_(True)

    def scalar(parameters):
        w = parameters[:nweight].reshape_as(weight)
        b = parameters[nweight:]
        return _apply(F.linear(x, w, b), activation, negative_slope).sum()

    value = scalar(theta)
    gradient = torch.autograd.grad(value, theta)[0].detach()

    hessian = None
    if theta.numel() <= max_params:
        hessian = torch.autograd.functional.hessian(scalar, theta).detach()

    return BlockMeasurement(
        value.detach(), gradient, hessian, spectrum(hessian, atol=atol, rtol=rtol)
    )


def analytic_hessian(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str,
    *,
    max_params: int = 256,
    negative_slope: float = 0.01,
) -> torch.Tensor:
    """Construct the analytic fixed-input Hessian in weight-then-bias order.

    This independent small-block reference rejects an over-budget request and
    nonsmooth activation points before allocating its dense result.
    """
    _budget(max_params)
    _validate(x, weight, bias, activation, negative_slope)

    nweight = weight.numel()
    nparams = nweight + bias.numel()
    if nparams > max_params:
        raise ValueError("dense analytic Hessian exceeds max_params")

    x, weight, bias = x.detach(), weight.detach(), bias.detach()
    matrix = x.new_zeros((nparams, nparams))
    if activation != "tanh":
        return matrix

    z = F.linear(x, weight, bias)
    y = torch.tanh(z)
    second = -2 * y * (1 - y.square())
    augmented = torch.cat((x, x.new_ones((x.shape[0], 1))), dim=1)

    for neuron in range(weight.shape[0]):
        indices = torch.cat(
            (
                torch.arange(
                    neuron * weight.shape[1],
                    (neuron + 1) * weight.shape[1],
                    device=x.device,
                ),
                torch.tensor([nweight + neuron], device=x.device),
            )
        )
        block = torch.einsum("n,ni,nj->ij", second[:, neuron], augmented, augmented)
        matrix[indices[:, None], indices[None, :]] = block
    return matrix
