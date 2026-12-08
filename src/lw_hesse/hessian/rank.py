"""Numerical rank and normalizations for a supplied signed spectrum."""

import math

import numpy as np


def spectrum_rank(eigenvalues, width, *, atol=1e-10, rtol=1e-6):
    """Count |lambda| > atol + rtol * max(|lambda|), using one layer threshold.

    ``width`` is the number of neurons; the spectrum length is the parameter
    count p, which must be divisible by width. Normalizations are rank/p and
    rank/width. No eigenvalues are inferred from aggregate statistics.
    """
    values = np.asarray(eigenvalues, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("eigenvalues must be a nonempty finite vector")
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width <= 0
        or values.size % width
    ):
        raise ValueError(
            "width must be a positive integer dividing the spectrum length"
        )

    atol, rtol = float(atol), float(rtol)
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")

    threshold = atol + rtol * float(np.max(np.abs(values)))
    if not math.isfinite(threshold):
        raise ValueError("rank threshold overflowed")
    rank = int(np.count_nonzero(np.abs(values) > threshold))
    p = int(values.size)

    return {
        "rank": rank,
        "p": p,
        "m": width,
        "threshold": threshold,
        "rank_over_p": rank / p,
        "rank_over_m": rank / width,
        "atol": atol,
        "rtol": rtol,
    }
