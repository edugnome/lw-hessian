"""Measure layers after a parameter update and write a numerical snapshot."""

import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from .compact import compact_local_hessians
from .dense import compute_local_hessians_for_chunks
from .metrics.hessian import signed_extreme_ratio
from .metrics.linear_algebra import get_eigenvalues, get_rank
from .metrics.stats import compute_tensor_statistics


@dataclass(frozen=True)
class DenseMeasurement:
    hessian: object = None
    statistics: object = None
    eigenvalues: object = None
    eigenvalue_statistics: object = None
    rank: object = None
    extreme_ratio: object = None


def _dense_measurements(model, inputs):
    """Compute entry and eigenvalue statistics for each dense Hessian."""
    measurements = {}
    for index, hessian in compute_local_hessians_for_chunks(model, inputs).items():
        statistics = compute_tensor_statistics(hessian)
        eigenvalues = get_eigenvalues(hessian)
        eigenvalue_statistics = compute_tensor_statistics(eigenvalues)
        rank = get_rank(hessian)
        extreme_ratio = signed_extreme_ratio(eigenvalues)
        measurements[index] = DenseMeasurement(
            hessian=hessian,
            statistics=statistics,
            eigenvalues=eigenvalues,
            eigenvalue_statistics=eigenvalue_statistics,
            rank=rank,
            extreme_ratio=extreme_ratio,
        )
    return measurements


def measure_snapshot(model, inputs, grads, *, hessian_mode):
    """Measure parameters, compact/dense Hessians and pre-update gradients."""
    parameters = dict(model.named_parameters())
    param_metrics = {}
    for name, param in parameters.items():
        rank = get_rank(param) if param.dim() == 2 else None
        param_metrics[name] = (rank, compute_tensor_statistics(param))

    compact = compact_local_hessians(model, inputs)
    dense = _dense_measurements(model, inputs) if hessian_mode == "dense" else {}
    grad_stats = {name: compute_tensor_statistics(grad) for name, grad in grads.items()}

    layers = {}
    layer_idx = 0
    for name, param in parameters.items():
        if name.endswith("weight"):
            measurement = dense.get(layer_idx, DenseMeasurement())
            layers[f"layer.{layer_idx}"] = {
                "weights": param,
                "weights_rank": param_metrics[name][0],
                "weights_statistics": param_metrics[name][1],
                "hessian": measurement.hessian,
                "hessian_compact": compact[layer_idx],
                "hessian_statistics": measurement.statistics if layer_idx != 0 else {},
                "hessian_eigenvalues": measurement.eigenvalues
                if layer_idx != 0
                else {},
                "hessian_eigenvalue_statistics": measurement.eigenvalue_statistics
                if layer_idx != 0
                else {},
                "hessian_rank": (
                    int(measurement.rank.long())
                    if hessian_mode == "dense"
                    else compact[layer_idx]["rank"]
                )
                if layer_idx != 0
                else {},
                "hessian_signed_extreme_ratio": measurement.extreme_ratio
                if layer_idx != 0
                else {},
                "gradient": grads[name],
                "gradient_statistics": grad_stats[name],
            }
            layer_idx += 1
        elif name.endswith("bias"):
            layer = layers[f"layer.{layer_idx - 1}"]
            layer["bias"] = param
            layer["bias_statistics"] = param_metrics[name][1]
            layer["bias_gradient"] = grads[name]
            layer["bias_gradient_statistics"] = grad_stats[name]
    return layers


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_snapshot(
    layers,
    *,
    profile,
    regression_loss,
    dataset_type,
    class_metadata,
    hessian_mode,
    iteration,
    scores,
    loss,
    save_dir,
):
    """Assemble methodology and scores, then exclusively create the JSON file."""
    layers["methodology"] = {
        "profile": profile,
        "regression_loss": regression_loss if dataset_type == "regression" else None,
        "classification": class_metadata,
        "hessian_mode": hessian_mode,
        "hessian": "sum of layer outputs at fixed inputs, differentiated with respect to layer parameters",
        "hessian_signed_extreme_ratio": "largest signed eigenvalue divided by smallest signed eigenvalue",
        "first_layer_top_level_hessian_summary_fields": "not recorded",
    }
    layers["iteration"] = iteration
    layers["scores"] = scores
    scores["train_loss"] = float(loss.item())

    path = os.path.join(save_dir, f"{iteration}-data.json")
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(_json_safe(layers), stream, allow_nan=False)
    print(f"Model data saved to {path}")
