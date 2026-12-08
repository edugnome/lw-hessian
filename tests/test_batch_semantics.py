"""Model, split and measurement schedule contracts."""

import pytest
from torch import nn


def test_observed_profiles_and_complete_cohort():
    from lw_hesse.batch.profiles import observed_profiles
    from lw_hesse.batch.models import create_model

    profiles = observed_profiles()
    assert sum(len(v) for v in profiles.values()) == 76
    assert (
        sum(
            all(v in variants for v in ("no", "sure", "huge"))
            for variants in profiles.values()
        )
        == 24
    )
    configured = create_model("Iris", "huge")
    observed = create_model("Iris", "huge", profile="observed")
    assert [
        (m.in_features, m.out_features)
        for m in configured.modules()
        if isinstance(m, nn.Linear)
    ] == [(4, 32), (32, 16), (16, 3)]
    assert [
        (m.in_features, m.out_features)
        for m in observed.modules()
        if isinstance(m, nn.Linear)
    ] == [(4, 128), (128, 32), (32, 3)]


def test_real_split_order_and_regression_loss_shape(tmp_path):
    from lw_hesse.batch.trainers import RegressionTrainer

    trainer = RegressionTrainer(
        "Diabetes",
        batch_size=4,
        data_dir=tmp_path,
        output_dir=tmp_path,
        smoke=True,
    )
    train_x, train_y = trainer.train_loader.dataset.tensors
    test_x, test_y = trainer.test_loader.dataset.tensors
    assert train_x.shape == (353, 10) and train_y.shape == (353,)
    assert test_x.shape == (89, 10) and test_y.shape == (89,)


def test_checkpoints_at_50_and_100(tmp_path, monkeypatch):
    import lw_hesse.batch.trainers as t

    trainer = t.ClassificationTrainer(
        "Iris", batch_size=4, data_dir=tmp_path, output_dir=tmp_path
    )
    trainer.iterations = 100
    monkeypatch.setattr(t, "create_model", lambda *args, **kwargs: nn.Linear(4, 3))
    monkeypatch.setattr(trainer, "evaluate", lambda model: {})
    recorded = []
    monkeypatch.setattr(
        trainer, "save_model_data", lambda *args: recorded.append(args[-1])
    )

    class Loss(nn.Module):
        def forward(self, preds, target):
            return preds.square().mean() + 1

    trainer.loss_fn = Loss()
    trainer._train_one_variant("no")
    assert recorded == [50, 100]


def test_observed_cohort_dry_plan():
    import os
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "-m",
        "lw_hesse.batch",
        "--dataset",
        "all",
        "--variant",
        "all",
        "--profile",
        "observed",
        "--cohort",
        "complete",
        "--dry-run",
    ]
    result = subprocess.run(cmd, text=True, capture_output=True, env=os.environ.copy())
    assert result.returncode == 0, result.stderr
    assert len(result.stdout.strip().splitlines()) == 72


def test_out_of_range_labels_require_explicit_policy(tmp_path):
    import numpy as np
    import pytest
    from lw_hesse.batch.datasets import prepare_dataset
    from lw_hesse.batch.trainers import ClassificationTrainer

    for name, labels in [
        ("Make Biclusters", [0, 1, 2, 3]),
        ("Make Checkerboard", [0, 2]),
    ]:
        _, _, y, yt = prepare_dataset(name, "classification", tmp_path)
        assert np.unique(np.concatenate((y, yt))).tolist() == labels
        with pytest.raises(ValueError, match="class labels"):
            ClassificationTrainer(
                name, batch_size=4, data_dir=tmp_path, output_dir=tmp_path
            )
        if name == "Make Biclusters":
            with pytest.raises(ValueError, match="adapt-output"):
                ClassificationTrainer(
                    name,
                    batch_size=4,
                    data_dir=tmp_path,
                    output_dir=tmp_path,
                    class_policy="fit-labels",
                )
        trainer = ClassificationTrainer(
            name,
            batch_size=4,
            data_dir=tmp_path,
            output_dir=tmp_path,
            class_policy="fit-labels",
            adapt_output=True,
        )
        assert trainer.class_metadata["original_labels"] == labels
        assert trainer.class_metadata["runtime_output_dim"] == len(labels)


@pytest.mark.parametrize(("policy", "shape"), [("paired", (4,)), ("all-pairs", (4, 4))])
def test_regression_loss_policy(tmp_path, monkeypatch, policy, shape):
    from lw_hesse.batch.trainers import RegressionTrainer

    trainer = RegressionTrainer(
        "Diabetes",
        batch_size=4,
        data_dir=tmp_path,
        output_dir=tmp_path,
        smoke=True,
        regression_loss=policy,
    )

    class ShapeCheckedMSE(nn.MSELoss):
        def forward(self, predictions, targets):
            assert predictions.shape == targets.shape == shape
            return super().forward(predictions, targets)

    trainer.loss_fn = ShapeCheckedMSE()
    monkeypatch.setattr(trainer, "save_model_data", lambda *args: None)
    trainer._train_one_variant("no")


def test_public_runner_groups_variants_per_dataset(monkeypatch, tmp_path):
    from lw_hesse.batch import experiment

    seen = []

    class FakeTrainer:
        def __init__(self, dataset_name, **kwargs):
            self.dataset_name = dataset_name
            seen.append(("init", dataset_name))

        def _train_one_variant(self, variant):
            seen.append((self.dataset_name, variant))

    monkeypatch.setattr(experiment, "ClassificationTrainer", FakeTrainer)
    monkeypatch.setattr(experiment, "RegressionTrainer", FakeTrainer)
    experiment.run_jobs(
        [
            ("classification", "Iris", "no"),
            ("classification", "Iris", "sure"),
            ("regression", "Diabetes", "no"),
        ],
        data_dir=tmp_path,
        output_dir=tmp_path,
    )
    assert seen == [
        ("init", "Iris"),
        ("Iris", "no"),
        ("Iris", "sure"),
        ("init", "Diabetes"),
        ("Diabetes", "no"),
    ]


def test_gradient_precedes_update_and_snapshot_follows_it(tmp_path, monkeypatch):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    import lw_hesse.batch.trainers as trainers

    trainer = trainers.RegressionTrainer(
        "Diabetes", batch_size=1, data_dir=tmp_path, output_dir=tmp_path, smoke=True
    )
    trainer.train_loader = DataLoader(
        TensorDataset(torch.tensor([[2.0]]), torch.tensor([0.0]))
    )
    trainer.loss_fn = nn.MSELoss()
    trainer.optimizer_cls, trainer.optimizer_args = torch.optim.SGD, {"lr": 0.1}
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    monkeypatch.setattr(trainers, "create_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(trainer, "evaluate", lambda model: {})
    seen = []
    monkeypatch.setattr(
        trainer,
        "save_model_data",
        lambda model, x, grads, *args: seen.append(
            (grads["weight"].item(), model.weight.item())
        ),
    )
    trainer._train_one_variant("no")
    assert len(seen) == 1
    assert seen[0] == pytest.approx((8.0, 0.2))


def test_early_stop_occurs_after_evaluation_but_before_checkpoint(
    tmp_path, monkeypatch
):
    import lw_hesse.batch.trainers as trainers

    trainer = trainers.ClassificationTrainer(
        "Iris", batch_size=4, data_dir=tmp_path, output_dir=tmp_path
    )
    trainer.iterations = 50
    monkeypatch.setattr(
        trainers, "create_model", lambda *args, **kwargs: nn.Linear(4, 3)
    )
    events = []
    monkeypatch.setattr(
        trainer, "evaluate", lambda model: events.append("evaluate") or {}
    )
    monkeypatch.setattr(trainer, "save_model_data", lambda *args: events.append("save"))

    class StopAtFifty(nn.Module):
        def __init__(self):
            super().__init__()
            self.count = 0

        def forward(self, preds, target):
            self.count += 1
            return preds.sum() * 0 + (0 if self.count == 50 else 1)

    trainer.loss_fn = StopAtFifty()
    assert trainer._train_one_variant("no") is True
    assert events == ["evaluate"]


def test_snapshot_preserves_empty_fields_nulls_and_order(tmp_path):
    import json
    import torch
    from lw_hesse.batch.trainers import RegressionTrainer

    trainer = RegressionTrainer(
        "Diabetes", batch_size=1, data_dir=tmp_path, output_dir=tmp_path, smoke=True
    )
    model = nn.Sequential(nn.Linear(1, 2), nn.Tanh(), nn.Linear(2, 1))
    inputs = torch.tensor([[1.0]])
    model(inputs).sum().backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters()}
    trainer.save_model_data(
        model,
        inputs,
        grads,
        {"missing": float("nan")},
        torch.tensor(1.0),
        str(tmp_path),
        1,
    )
    state = json.loads((tmp_path / "1-data.json").read_text())
    assert list(state) == ["layer.0", "layer.1", "methodology", "iteration", "scores"]
    assert state["layer.0"]["hessian"] is None
    assert (
        state["methodology"]["first_layer_top_level_hessian_summary_fields"]
        == "not recorded"
    )
    for name in ("weights", "bias", "gradient", "bias_gradient"):
        assert f"{name}_statistics" in state["layer.0"]
        assert f"{name}_spectral" not in state["layer.0"]
    for field in (
        "hessian_statistics",
        "hessian_eigenvalues",
        "hessian_eigenvalue_statistics",
        "hessian_rank",
        "hessian_signed_extreme_ratio",
    ):
        assert state["layer.0"][field] == {}
    assert state["layer.1"]["hessian_statistics"] is None
    assert state["scores"] == {"missing": None, "train_loss": 1.0}


def test_iris_scaling_is_fitted_before_the_split(tmp_path):
    import numpy as np
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from lw_hesse.batch.datasets import prepare_dataset

    data = load_iris()
    expected = train_test_split(
        StandardScaler().fit(data.data).transform(data.data),
        data.target,
        test_size=0.2,
        random_state=42,
    )
    actual = prepare_dataset("Iris", "classification", tmp_path)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)


def test_unknown_profile_and_loss_values_are_not_accepted(tmp_path):
    from lw_hesse.batch.models import create_model
    from lw_hesse.batch.trainers import RegressionTrainer

    with pytest.raises(ValueError, match="Unknown profile"):
        create_model("Iris", "no", profile="unknown-profile")
    with pytest.raises(ValueError, match="regression"):
        RegressionTrainer(
            "Diabetes",
            batch_size=4,
            data_dir=tmp_path,
            output_dir=tmp_path,
            regression_loss="unknown-loss",
        )


def test_all_pairs_loss_compares_each_prediction_to_every_target(tmp_path):
    import torch
    from lw_hesse.batch.trainers import RegressionTrainer

    trainer = RegressionTrainer(
        "Diabetes",
        batch_size=2,
        data_dir=tmp_path,
        output_dir=tmp_path,
        regression_loss="all-pairs",
    )
    predictions = torch.tensor([[1.0], [3.0]])
    targets = torch.tensor([0.0, 2.0])
    assert trainer._batch_loss(predictions, targets).item() == pytest.approx(3.0)
