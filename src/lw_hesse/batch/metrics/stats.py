from typing import TypedDict

import numpy as np
import torch
from scipy.signal import welch
from scipy.stats import kurtosis, skew


class Histogram(TypedDict):
    bins: list[float]
    counts: list[int]


class WelchSpectrum(TypedDict):
    freqs: list[float]
    psd: list[float]


class Peak(TypedDict):
    frequency: float
    amplitude: float


class TensorStatistics(TypedDict):
    mean: float
    std: float | None
    min: float
    max: float
    skewness: float
    kurtosis: float
    histogram: Histogram
    welch: WelchSpectrum
    top_peaks: list[Peak]


def compute_tensor_statistics(t: torch.Tensor, fs: float = 1.0) -> TensorStatistics:
    """Summarize tensor entries and their coordinate-index Welch spectrum."""
    arr = t.cpu().detach().flatten()
    values = arr.numpy()
    counts, bins = np.histogram(values, bins=20)

    freqs, psd = welch(values, fs=fs, nperseg=min(len(arr), 256))
    peak_indices = np.argsort(psd)[-3:][::-1]

    return {
        "mean": float(torch.mean(arr)),
        "std": float(torch.std(arr)) if arr.numel() > 1 else None,
        "min": float(torch.min(arr)),
        "max": float(torch.max(arr)),
        "skewness": float(skew(values)),
        "kurtosis": float(kurtosis(values)),
        "histogram": {"bins": bins.tolist(), "counts": counts.tolist()},
        "welch": {"freqs": freqs.tolist(), "psd": psd.tolist()},
        "top_peaks": [
            {"frequency": float(freqs[i]), "amplitude": float(psd[i])}
            for i in peak_indices
        ],
    }
