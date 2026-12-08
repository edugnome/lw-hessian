"""Spectrum and conditioning of a small symmetric matrix."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Spectrum:
    status: str
    mathematical_status: str
    rank: int | None
    condition: float | None
    effective_condition: float | None
    participation_ratio: float | None
    eigenvalues: torch.Tensor | None
    atol: float
    rtol: float
    threshold: float | None


def spectrum(
    matrix: torch.Tensor | None, *, atol: float = 1e-12, rtol: float = 1e-10
) -> Spectrum:
    """Count absolute eigenvalues strictly above ``atol + rtol * max(abs(lambda))``.

    ``missing`` means no matrix was supplied; ``zero`` requires every entry
    to be zero. For nonzero matrices ``regular`` and ``singular`` refer to
    numerical rank, not a proof of exact invertibility. ``condition`` is set
    only at full numerical rank; ``effective_condition`` uses the active
    eigenvalues. The participation ratio uses the entire absolute spectrum.
    """
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("spectral tolerances must be finite and nonnegative")
    if matrix is None:
        return Spectrum(
            "missing", "unknown", None, None, None, None, None, atol, rtol, None
        )

    _validate_symmetric_matrix(matrix)
    eigenvalues = torch.linalg.eigvalsh((matrix + matrix.T) / 2)
    magnitudes = eigenvalues.abs()
    threshold = atol + rtol * magnitudes.max().item()
    active = magnitudes[magnitudes > threshold]
    rank = active.numel()

    is_zero = bool(torch.count_nonzero(matrix).item() == 0)
    status = (
        "zero" if is_zero else ("regular" if rank == matrix.shape[0] else "singular")
    )
    condition = (active.max() / active.min()).item() if status == "regular" else None
    effective = (active.max() / active.min()).item() if rank else None

    peak = magnitudes.max().item()
    participation = None
    if peak > 0:
        normalized = magnitudes.to(torch.float64) / peak
        participation = (normalized.sum().square() / normalized.square().sum()).item()

    return Spectrum(
        status,
        "zero" if is_zero else "unknown",
        rank,
        condition,
        effective,
        participation,
        eigenvalues,
        atol,
        rtol,
        threshold,
    )


def _validate_symmetric_matrix(matrix):
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be nonempty and square")
    if (
        matrix.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(matrix).all()
    ):
        raise ValueError("matrix must contain finite float32 or float64 values")
    # Hessian accumulation may differ by a few ulps across transposed entries.
    # This tolerance is for symmetry validation, not numerical rank.
    eps = torch.finfo(matrix.dtype).eps
    symmetry_atol = 16 * eps * matrix.abs().max().item()
    if not torch.allclose(matrix, matrix.T, atol=symmetry_atol, rtol=16 * eps):
        raise ValueError("matrix must be symmetric")
