"""Configured and observed profiles retain their independent dimensions."""

from collections import Counter

from lw_hesse.batch.registry import DATASET_CONFIG
from lw_hesse.batch.architectures import DATASET_ARCHITECTURE_CONFIGS
from lw_hesse.batch.profiles import observed_profiles


def test_configured_shape_registry_and_observed_coverage():
    profiles = observed_profiles()
    names = {n for group in DATASET_CONFIG.values() for n in group}
    assert len(names) == 32 and set(profiles) <= names
    assert len(profiles) == 26 and sum(len(v) == 3 for v in profiles.values()) == 24
    counts = Counter()
    same = Counter()
    for name, variants in profiles.items():
        config = DATASET_ARCHITECTURE_CONFIGS[name]
        for variant, chain in variants.items():
            counts[variant] += 1
            assert (chain[0], chain[-1]) == (config["in"], config["out"])
            same[variant] += chain[1:-1] == config["hidden_layers"][variant]
    assert counts == {"no": 26, "sure": 26, "huge": 24}
    assert same == {"no": 25, "sure": 25, "huge": 17}
    assert profiles["Iris"]["huge"] == [4, 128, 32, 3]


def test_dataset_iteration_order():
    assert list(DATASET_CONFIG) == ["classification", "regression"]
    assert list(DATASET_CONFIG["classification"]) == [
        "Iris",
        "Wine",
        "Breast Cancer Wisconsin",
        "Digits",
        "SpamBase",
        "Make Classification",
        "Make Blobs",
        "Titanic Dataset",
        "Adult Income",
        "Credit Card Fraud Detection",
        "Make Biclusters",
        "Make Checkerboard",
        "Make Circles",
        "Make Gaussian Quantiles",
        "Make Hastie 10 2",
        "Make Moons",
        "Make Multilabel Classification",
    ]
    assert list(DATASET_CONFIG["regression"]) == [
        "Diabetes",
        "Energy Efficiency",
        "Airfoil Self-Noise",
        "Concrete Compressive Strength",
        "Make Regression",
        "House Prices Dataset",
        "Make Friedman1",
        "Make Friedman2",
        "Make Friedman3",
        "Make Low Rank Matrix",
        "Make S Curve",
        "Make Sparse SPD Matrix",
        "Make Sparse Uncorrelated",
        "Make SPD Matrix",
        "Make Swiss Roll",
    ]


def test_registry_uses_functional_loader_name():
    for group in DATASET_CONFIG.values():
        for settings in group.values():
            assert callable(settings["prepare_dataset"])
            assert set(settings) == {
                "iterations",
                "loss_function",
                "optimizer",
                "prepare_dataset",
            }
