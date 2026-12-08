"""Dataset loaders, optimizers and training budgets for the 32 batch tasks."""

from collections.abc import Callable, Sequence
from typing import Never, TypedDict

import numpy as np
import torch.nn as nn
import torch.optim as optim

from . import datasets


class LossSettings(TypedDict):
    type: type[nn.Module]
    args: dict[str, Never]  # both loss functions use their default constructor


class SGDOptions(TypedDict):
    lr: float
    momentum: float


class OptimizerSettings(TypedDict):
    type: type[optim.SGD]
    args: SGDOptions


class DatasetSettings(TypedDict):
    iterations: int
    loss_function: LossSettings
    optimizer: OptimizerSettings
    prepare_dataset: Callable[[], Sequence[np.ndarray]]


def _settings(
    prepare: Callable[[], Sequence[np.ndarray]],
    loss: type[nn.Module],
    *,
    steps: int,
    lr: float,
) -> DatasetSettings:
    return {
        "iterations": steps,
        "loss_function": {"type": loss, "args": {}},
        "optimizer": {"type": optim.SGD, "args": {"lr": lr, "momentum": 0.9}},
        "prepare_dataset": prepare,
    }


DATASET_CONFIG: dict[str, dict[str, DatasetSettings]] = {
    "classification": {
        "Iris": _settings(
            datasets.prepare_iris_data, nn.CrossEntropyLoss, steps=1000, lr=0.01
        ),
        "Wine": _settings(
            datasets.prepare_wine_data, nn.CrossEntropyLoss, steps=1000, lr=0.01
        ),
        "Breast Cancer Wisconsin": _settings(
            datasets.prepare_breast_cancer_data,
            nn.CrossEntropyLoss,
            steps=2000,
            lr=0.01,
        ),
        "Digits": _settings(
            datasets.prepare_digits_data, nn.CrossEntropyLoss, steps=2000, lr=0.01
        ),
        "SpamBase": _settings(
            datasets.prepare_spambase_data, nn.CrossEntropyLoss, steps=2000, lr=0.001
        ),
        "Make Classification": _settings(
            datasets.prepare_make_classification_data,
            nn.CrossEntropyLoss,
            steps=1000,
            lr=0.01,
        ),
        "Make Blobs": _settings(
            datasets.prepare_make_blobs_data, nn.CrossEntropyLoss, steps=1000, lr=0.01
        ),
        "Titanic Dataset": _settings(
            datasets.prepare_titanic_data, nn.CrossEntropyLoss, steps=2000, lr=0.01
        ),
        "Adult Income": _settings(
            datasets.prepare_adult_income_data, nn.CrossEntropyLoss, steps=2000, lr=0.01
        ),
        "Credit Card Fraud Detection": _settings(
            datasets.prepare_credit_card_fraud_data,
            nn.CrossEntropyLoss,
            steps=3000,
            lr=0.001,
        ),
        "Make Biclusters": _settings(
            datasets.prepare_make_biclusters_data,
            nn.CrossEntropyLoss,
            steps=1000,
            lr=0.01,
        ),
        "Make Checkerboard": _settings(
            datasets.prepare_make_checkerboard_data,
            nn.CrossEntropyLoss,
            steps=1000,
            lr=0.01,
        ),
        "Make Circles": _settings(
            datasets.prepare_make_circles_data, nn.CrossEntropyLoss, steps=1000, lr=0.01
        ),
        "Make Gaussian Quantiles": _settings(
            datasets.prepare_make_gaussian_quantiles_data,
            nn.CrossEntropyLoss,
            steps=1000,
            lr=0.01,
        ),
        "Make Hastie 10 2": _settings(
            datasets.prepare_make_hastie_10_2_data,
            nn.CrossEntropyLoss,
            steps=1000,
            lr=0.01,
        ),
        "Make Moons": _settings(
            datasets.prepare_make_moons_data, nn.CrossEntropyLoss, steps=1000, lr=0.01
        ),
        "Make Multilabel Classification": _settings(
            datasets.prepare_make_multilabel_classification_data,
            nn.CrossEntropyLoss,
            steps=1000,
            lr=0.01,
        ),
    },
    "regression": {
        "Diabetes": _settings(
            datasets.prepare_diabetes_data, nn.MSELoss, steps=2000, lr=0.001
        ),
        "Energy Efficiency": _settings(
            datasets.prepare_energy_efficiency_data, nn.MSELoss, steps=3000, lr=0.001
        ),
        "Airfoil Self-Noise": _settings(
            datasets.prepare_airfoil_data, nn.MSELoss, steps=3000, lr=0.001
        ),
        "Concrete Compressive Strength": _settings(
            datasets.prepare_concrete_data, nn.MSELoss, steps=3000, lr=0.001
        ),
        "Make Regression": _settings(
            datasets.prepare_make_regression_data, nn.MSELoss, steps=1000, lr=0.001
        ),
        "House Prices Dataset": _settings(
            datasets.prepare_house_prices_data, nn.MSELoss, steps=3000, lr=0.001
        ),
        "Make Friedman1": _settings(
            datasets.prepare_make_friedman1_data, nn.MSELoss, steps=1000, lr=0.001
        ),
        "Make Friedman2": _settings(
            datasets.prepare_make_friedman2_data, nn.MSELoss, steps=1000, lr=0.001
        ),
        "Make Friedman3": _settings(
            datasets.prepare_make_friedman3_data, nn.MSELoss, steps=1000, lr=0.001
        ),
        "Make Low Rank Matrix": _settings(
            datasets.prepare_make_low_rank_matrix_data, nn.MSELoss, steps=1000, lr=0.001
        ),
        "Make S Curve": _settings(
            datasets.prepare_make_s_curve_data, nn.MSELoss, steps=1000, lr=0.001
        ),
        "Make Sparse SPD Matrix": _settings(
            datasets.prepare_make_sparse_spd_matrix_data,
            nn.MSELoss,
            steps=1000,
            lr=0.001,
        ),
        "Make Sparse Uncorrelated": _settings(
            datasets.prepare_make_sparse_uncorrelated_data,
            nn.MSELoss,
            steps=1000,
            lr=0.001,
        ),
        "Make SPD Matrix": _settings(
            datasets.prepare_make_spd_matrix_data, nn.MSELoss, steps=1000, lr=0.001
        ),
        "Make Swiss Roll": _settings(
            datasets.prepare_make_swiss_roll_data, nn.MSELoss, steps=1000, lr=0.001
        ),
    },
}
