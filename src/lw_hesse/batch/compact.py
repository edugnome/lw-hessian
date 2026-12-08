"""Block spectra of layer-output Hessians at fixed inputs.

Each output neuron's parameters form an independent block. No full
parameter-count-squared matrix is constructed.
"""

import torch
from torch import nn

from .dense import chunkify_model_with_activations


def _piecewise_measurement(activation, z):
    has_kink = (
        activation is not None
        and not (
            isinstance(activation, nn.LeakyReLU) and activation.negative_slope == 1
        )
        and bool((z == 0).any())
    )
    return {
        "status": "undefined_at_kink" if has_kink else "structural_zero",
        "rank": None if has_kink else 0,
    }


def _smooth_measurement(layer, activation, current, z, nparams):
    if isinstance(activation, nn.Tanh):
        a = torch.tanh(z)
        second = -2 * a * (1 - a.square())
    elif isinstance(activation, nn.Sigmoid):
        a = torch.sigmoid(z)
        second = a * (1 - a) * (1 - 2 * a)
    else:
        raise ValueError(f"Unsupported compact activation: {type(activation).__name__}")

    augmented = current
    if layer.bias is not None:
        augmented = torch.cat((current, torch.ones_like(current[:, :1])), dim=1)
    spectra = []
    for neuron in range(layer.out_features):
        block = augmented.T @ (augmented * second[:, neuron, None])
        block = (block + block.T) * 0.5
        spectra.append(torch.linalg.eigvalsh(block))
    eig = torch.sort(torch.cat(spectra)).values
    tol = eig.abs().max() * nparams * torch.finfo(eig.dtype).eps
    return {
        "status": "computed",
        "rank": int((eig.abs() > tol).sum()),
        "eigenvalues": eig.cpu().tolist(),
        "signed_extreme_ratio": float(eig[-1] / eig[0]) if eig[0] != 0 else None,
    }


def compact_local_hessians(model, inputs):
    """Measure each local block, distinguishing kinks from smooth spectra."""
    result = {}
    current = inputs.detach()
    for index, (layer, activation) in enumerate(chunkify_model_with_activations(model)):
        if not isinstance(layer, nn.Linear):
            raise ValueError(
                f"Compact Hessian requires a Linear chunk, got {type(layer).__name__}"
            )
        with torch.no_grad():
            z = layer(current)
            nparams = sum(p.numel() for p in layer.parameters())
            item = {
                "parameter_count": nparams,
                "status": None,
                "rank": None,
                "eigenvalues": None,
                "signed_extreme_ratio": None,
            }
            if activation is None or isinstance(activation, (nn.ReLU, nn.LeakyReLU)):
                item.update(_piecewise_measurement(activation, z))
            else:
                item.update(_smooth_measurement(layer, activation, current, z, nparams))
            result[index] = item
            current = activation(z) if activation is not None else z
    return result
