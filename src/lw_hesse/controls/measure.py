"""Compact float64 spectra for the frozen, fixed-input second hidden block.

The scalar differentiated is the sum of tanh outputs over the given rows and
neurons. ``z`` contains the already computed input prefix: no model forward
pass, averaging, or training is performed here. The ReLU operator control uses
exactly the same frozen inputs and parameters, not a separately trained model.
"""

import math

import numpy as np


def _tanh_spectrum(u, preactivation, m, d):
    # For each neuron H_j = U.T @ diag(second[:, j]) @ U. Q is not
    # needed: R @ diag(second[:, j]) @ R.T has the same nonzero spectrum.
    _, r = np.linalg.qr(u.T, mode="reduced")
    y = np.tanh(preactivation)
    second = -2 * y * (1 - y * y)

    k = r.shape[0]
    p = m * (d + 1)
    eigenvalues = np.empty(p, dtype=np.float64)

    for j in range(m):
        start = j * (d + 1)
        block = (r * second[:, j]) @ r.T
        # Remove tiny antisymmetry from floating-point matrix multiplication.
        eigenvalues[start : start + k] = np.linalg.eigvalsh((block + block.T) / 2)
        eigenvalues[start + k : start + d + 1] = 0.0

    eigenvalues.sort()
    return eigenvalues


def measure(z, weight, bias, settings) -> dict:
    """Measure a layer without constructing its p-by-p Hessian.

    The signed tanh spectrum uses QR of U.T, where U = [z, 1], and one
    symmetric matrix of dimension at most min(batch, d + 1) per neuron.
    Its omitted directions are structural zeros. The rank threshold is strict
    and shared across the entire layer. ``singular_values`` are the values
    returned by the thin SVD of U; both spectra are sorted in NumPy's standard
    order (descending singular values, ascending signed eigenvalues).

    For the ReLU control, zero preactivation is detected by exact equality on
    the computed float64 snapshot ``z @ weight.T + bias``. This is a numerical
    convention, not a claim of infinite precision or a near-kink guarantee.
    Away from such computed kinks, its local Hessian and rank are exactly zero
    analytically. At a detected kink the classical Hessian is not measured.
    Norms are Euclidean/Frobenius, apart from the Hessian spectral norm.
    """
    z = np.asarray(z, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if z.ndim != 2 or weight.ndim != 2 or bias.ndim != 1:
        raise ValueError("expected z[batch, d], weight[m, d], bias[m]")
    batch, d = z.shape
    m = weight.shape[0]
    if not batch or not d or not m or weight.shape[1] != d or bias.shape != (m,):
        raise ValueError("incompatible or empty block shapes")
    if not all(np.isfinite(x).all() for x in (z, weight, bias)):
        raise ValueError("inputs and parameters must be finite")

    tolerances = {}
    for name in ("rank_atol", "rank_rtol", "input_atol", "input_rtol"):
        value = float(settings[name])
        if not math.isfinite(value) or value < 0:
            raise ValueError("tolerances must be finite and nonnegative")
        tolerances[name] = value

    with np.errstate(over="ignore", invalid="ignore"):
        preactivation = z @ weight.T + bias
    if not np.isfinite(preactivation).all():
        raise ValueError("computed float64 preactivations must be finite")

    u = np.column_stack((z, np.ones(batch, dtype=np.float64)))
    singular_values = np.linalg.svd(u, compute_uv=False)
    tau_u = tolerances["input_atol"] + tolerances["input_rtol"] * singular_values[0]
    rank_u = int(np.count_nonzero(singular_values > tau_u))

    p = m * (d + 1)
    eigenvalues = _tanh_spectrum(u, preactivation, m, d)
    magnitudes = np.abs(eigenvalues)
    spectral_norm = float(magnitudes.max())
    tau = tolerances["rank_atol"] + tolerances["rank_rtol"] * spectral_norm
    rank = int(np.count_nonzero(magnitudes > tau))

    nonsmooth = bool(np.any(preactivation == 0.0))
    return {
        "rank": rank,
        "rank_over_p": rank / p,
        "rank_over_m": rank / m,
        "rank_u": rank_u,
        "m_rank_u": m * rank_u,
        "p": p,
        "d": d,
        "m": m,
        "tau": float(tau),
        "tau_u": float(tau_u),
        "eig_min": float(eigenvalues[0]),
        "eig_max": float(eigenvalues[-1]),
        "z_norm": float(np.linalg.norm(z)),
        "u_norm": float(np.linalg.norm(u)),
        "weight_norm": float(np.linalg.norm(weight)),
        "bias_norm": float(np.linalg.norm(bias)),
        "preactivation_norm": float(np.linalg.norm(preactivation)),
        "hessian_frobenius_norm": float(np.linalg.norm(eigenvalues)),
        "hessian_spectral_norm": spectral_norm,
        "relu_status": "nonsmooth" if nonsmooth else "zero",
        "relu_rank": None if nonsmooth else 0,
        "singular_values": singular_values.tolist(),
        "eigenvalues": eigenvalues.tolist(),
    }
