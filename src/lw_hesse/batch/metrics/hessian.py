import torch
import numpy as np


def signed_extreme_ratio(eigenvalues):
    """Ratio of signed extreme eigenvalues, infinite when the minimum is zero."""
    lambda_min = torch.min(eigenvalues)
    lambda_max = torch.max(eigenvalues)
    if lambda_min == 0:
        return np.inf
    return lambda_max / lambda_min
