"""Prepare local tables and generated datasets for the batch series."""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.datasets import (
    load_iris,
    load_wine,
    load_breast_cancer,
    load_digits,
    load_diabetes,
    make_classification,
    make_regression,
    make_blobs,
    make_biclusters,
    make_checkerboard,
    make_circles,
    make_friedman1,
    make_friedman2,
    make_friedman3,
    make_gaussian_quantiles,
    make_hastie_10_2,
    make_low_rank_matrix,
    make_moons,
    make_multilabel_classification,
    make_s_curve,
    make_sparse_spd_matrix,
    make_sparse_uncorrelated,
    make_spd_matrix,
    make_swiss_roll,
)

from pathlib import Path
from contextvars import ContextVar

_DATA_DIR = ContextVar("batch_data_dir", default=None)


def prepare_dataset(name, dataset_type, data_dir):
    from .registry import DATASET_CONFIG

    token = _DATA_DIR.set(Path(data_dir))
    try:
        return DATASET_CONFIG[dataset_type][name]["prepare_dataset"]()
    finally:
        _DATA_DIR.reset(token)


def _scale_then_split(features, targets):
    """Fit the scaler on all rows, then split into training and test sets."""
    scaler = StandardScaler().fit(features)
    features = scaler.transform(features)
    return train_test_split(features, targets, test_size=0.2, random_state=42)


def _data_file(name):
    directory = _DATA_DIR.get()
    if directory is None:
        raise ValueError("Pass an explicit data directory via prepare_dataset")
    return directory / name


def prepare_iris_data():
    data = load_iris()
    X, y = data.data, data.target
    return _scale_then_split(X, y)


def prepare_wine_data():
    data = load_wine()
    X, y = data.data, data.target
    return _scale_then_split(X, y)


def prepare_breast_cancer_data():
    data = load_breast_cancer()
    X, y = data.data, data.target
    return _scale_then_split(X, y)


def prepare_digits_data():
    data = load_digits()
    X, y = data.data, data.target
    return _scale_then_split(X, y)


def prepare_spambase_data():
    df = pd.read_csv(_data_file("spambase.csv"))
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return _scale_then_split(X, y)


def prepare_make_classification_data():
    X, y = make_classification(
        n_samples=1000, n_features=10, n_informative=5, n_classes=2, random_state=42
    )
    return _scale_then_split(X, y)


def prepare_make_blobs_data():
    X, y = make_blobs(n_samples=1000, centers=3, n_features=2, random_state=42)
    return _scale_then_split(X, y)


def prepare_titanic_data():
    df = pd.read_csv(_data_file("titanic.csv"))
    df = df.dropna(subset=["sex", "age", "fare", "class", "survived"])
    df["sex"] = df["sex"].map({"male": 0, "female": 1})
    df["class"] = df["class"].map({"Third": 0, "Second": 1, "First": 2})

    X = df[["sex", "age", "fare", "class"]].values
    y = df["survived"].values
    return _scale_then_split(X, y)


def prepare_adult_income_data():
    df = pd.read_csv(_data_file("adult.csv"))
    df = df.dropna()
    df["income"] = df["income"].apply(lambda x: 1 if x.strip() == ">50K" else 0)
    df["gender"] = df["gender"].map({"Male": 0, "Female": 1})
    X = df[["age", "educational-num", "gender", "hours-per-week"]].values
    y = df["income"].values
    return _scale_then_split(X, y)


def prepare_credit_card_fraud_data():
    df = pd.read_csv(_data_file("creditcard.csv"))
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return _scale_then_split(X, y)


def prepare_diabetes_data():
    data = load_diabetes()
    X, y = data.data, data.target
    return _scale_then_split(X, y)


def prepare_make_regression_data():
    X, y = make_regression(
        n_samples=1000, n_features=10, n_informative=7, noise=10.0, random_state=42
    )
    return _scale_then_split(X, y)


def prepare_energy_efficiency_data():
    df = pd.read_csv(_data_file("energy_efficiency.csv"))
    X = df.drop(columns=["Y1"]).values
    y = df["Y1"].values
    return _scale_then_split(X, y)


def prepare_airfoil_data():
    df = pd.read_csv(_data_file("airfoil_self_noise.csv"), sep="\t", header=None)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return _scale_then_split(X, y)


def prepare_concrete_data():
    df = pd.read_csv(_data_file("concrete_data.csv"))
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return _scale_then_split(X, y)


def prepare_house_prices_data():
    df = pd.read_csv(_data_file("house_prices.csv"))
    df = df.dropna(subset=["SalePrice"])
    numeric_cols = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF"]
    df = df.dropna(subset=numeric_cols)
    X = df[numeric_cols].values
    y = df["SalePrice"].values
    return _scale_then_split(X, y)


def prepare_make_biclusters_data():
    """Use the row-cluster membership to assign one class per sample."""
    X, rows, cols = make_biclusters(shape=(900, 5), n_clusters=4, random_state=42)
    X = X.astype(np.float32)
    y = np.argmax(rows, axis=0).astype(np.int64)
    return _scale_then_split(X, y)


def prepare_make_checkerboard_data():
    """Use the first maximal row membership as the class label."""
    X, rows, cols = make_checkerboard(shape=(200, 5), n_clusters=2, random_state=42)
    X = X.astype(np.float32)
    y = np.argmax(rows, axis=0).astype(np.int64)
    return _scale_then_split(X, y)


def prepare_make_circles_data():
    X, y = make_circles(n_samples=1000, noise=0.05, factor=0.5, random_state=42)
    return _scale_then_split(X, y)


def prepare_make_gaussian_quantiles_data():
    X, y = make_gaussian_quantiles(
        n_samples=1000, n_features=2, n_classes=2, random_state=42
    )
    return _scale_then_split(X, y)


def prepare_make_hastie_10_2_data():
    X, y = make_hastie_10_2(n_samples=1000, random_state=42)
    y = ((y + 1) // 2).astype(np.int64)
    return _scale_then_split(X, y)


def prepare_make_moons_data():
    X, y = make_moons(n_samples=1000, noise=0.05, random_state=42)
    return _scale_then_split(X, y)


def prepare_make_multilabel_classification_data():
    """Reduce each multilabel indicator vector to one class using argmax."""
    X, Y = make_multilabel_classification(
        n_samples=500, n_features=10, n_classes=3, random_state=42
    )
    y = np.argmax(Y, axis=1).astype(np.int64)

    return _scale_then_split(X, y)


def prepare_make_friedman1_data():
    X, y = make_friedman1(n_samples=1000, n_features=10, noise=1.0, random_state=42)
    return _scale_then_split(X, y)


def prepare_make_friedman2_data():
    X, y = make_friedman2(n_samples=1000, noise=1.0, random_state=42)
    return _scale_then_split(X, y)


def prepare_make_friedman3_data():
    X, y = make_friedman3(n_samples=1000, noise=1.0, random_state=42)
    return _scale_then_split(X, y)


def prepare_make_low_rank_matrix_data():
    """Regress the sum of each row of the generated low-rank matrix."""
    X = make_low_rank_matrix(
        n_samples=500, n_features=10, effective_rank=5, random_state=42
    )
    y = X.sum(axis=1)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    return _scale_then_split(X, y)


def prepare_make_s_curve_data():
    """Use the curve parameter as the regression target."""
    X, t = make_s_curve(n_samples=1000, noise=0.1, random_state=42)
    X = X.astype(np.float32)
    t = t.astype(np.float32)
    return _scale_then_split(X, t)


def prepare_make_sparse_spd_matrix_data():
    """Flatten each sparse SPD matrix and predict the sum of its entries."""
    Xs, ys = [], []
    for i in range(100):
        M_i = make_sparse_spd_matrix(n_dim=10, alpha=0.95, random_state=42 + i)
        Xs.append(M_i.flatten())
        ys.append(M_i.sum())
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)

    return _scale_then_split(Xs, ys)


def prepare_make_sparse_uncorrelated_data():
    X, y = make_sparse_uncorrelated(n_samples=1000, n_features=10, random_state=42)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    return _scale_then_split(X, y)


def prepare_make_spd_matrix_data():
    """Flatten each SPD matrix and predict the sum of its entries."""
    Xs, ys = [], []
    for i in range(100):
        M = make_spd_matrix(n_dim=10, random_state=42 + i)
        Xs.append(M.flatten())
        ys.append(M.sum())
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)

    return _scale_then_split(Xs, ys)


def prepare_make_swiss_roll_data():
    X, t = make_swiss_roll(n_samples=1000, noise=0.1, random_state=42)
    X = X.astype(np.float32)
    t = t.astype(np.float32)
    return _scale_then_split(X, t)
