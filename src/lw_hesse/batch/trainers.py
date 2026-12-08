"""Train one variant and record per-layer measurements at the selected steps."""

import os
import datetime
from abc import ABC, abstractmethod
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from .datasets import prepare_dataset
from .registry import DATASET_CONFIG

from .metrics.gradients import extract_gradients_by_layer
from .models import create_model, DATASET_ARCHITECTURE_CONFIGS
from .dense import chunkify_model_with_activations
from .snapshot import measure_snapshot, write_snapshot


class Trainer(ABC):
    def __init__(
        self,
        dataset_name: str,
        dataset_type: str,  # "classification" или "regression"
        datetime_str: str | None = None,
        batch_size: int = 64,
        device: str = "cpu",
        data_dir=None,
        output_dir=None,
        smoke=False,
        profile="configured",
        hessian="compact",
        dense_max_parameters=1024,
        class_policy="strict",
        adapt_output=False,
        regression_loss="paired",
    ):
        """Configure the optimizer, loss and data loaders for one dataset."""
        if regression_loss not in ("paired", "all-pairs"):
            raise ValueError("unknown regression loss mode")
        self.regression_loss = regression_loss
        self.class_policy = class_policy
        self.adapt_output = adapt_output
        self.class_metadata = None
        self.hessian_mode = hessian
        self.dense_max_parameters = dense_max_parameters
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.smoke = smoke
        self.profile = profile
        self.dataset_name = dataset_name
        self.dataset_type = dataset_type

        if datetime_str is None:
            datetime_str = datetime.datetime.now().isoformat()
        self.date_str = datetime_str

        self.batch_size = batch_size

        self.dataset_conf = DATASET_CONFIG[dataset_type][dataset_name]

        self.iterations = self.dataset_conf["iterations"]
        loss_cls = self.dataset_conf["loss_function"]["type"]
        loss_args = self.dataset_conf["loss_function"]["args"]
        self.loss_fn = loss_cls(**loss_args)

        self.optimizer_cls = self.dataset_conf["optimizer"]["type"]
        self.optimizer_args = self.dataset_conf["optimizer"]["args"]

        self.dataset_preparer = self.dataset_conf["prepare_dataset"]

        self.device = device

        self.train_loader, self.test_loader = self._prepare_dataloaders()
        self.trained_results: dict[str, bool] = {}

    def _prepare_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """Build the train and test loaders; validate classification labels before fitting."""
        if self.dataset_preparer is None:
            raise ValueError(
                f"У датасета {self.dataset_name} не назначена функция prepare_dataset!"
            )

        X_train, X_test, y_train, y_test = prepare_dataset(
            self.dataset_name, self.dataset_type, self.data_dir
        )

        if self.dataset_type == "classification":
            y_train, y_test = self._prepare_class_labels(y_train, y_test)

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train)
        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        y_test_t = torch.tensor(y_test)

        if self.dataset_type == "classification":
            y_train_t = y_train_t.long()
            y_test_t = y_test_t.long()
        elif self.dataset_type == "regression":
            y_train_t = y_train_t.float()
            y_test_t = y_test_t.float()

        train_ds = TensorDataset(X_train_t, y_train_t)
        test_ds = TensorDataset(X_test_t, y_test_t)

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)

        return train_loader, test_loader

    def _prepare_class_labels(self, y_train, y_test):
        """Validate or encode labels and record any output adaptation."""
        labels = np.unique(np.concatenate((y_train, y_test)))
        configured_output = DATASET_ARCHITECTURE_CONFIGS[self.dataset_name]["out"]
        if self.class_policy == "fit-labels":
            labels = np.unique(y_train)
            if not np.isin(y_test, labels).all():
                raise ValueError(
                    f"{self.dataset_name}: test split contains a class absent from training"
                )
            if len(labels) > configured_output and not self.adapt_output:
                raise ValueError(
                    f"{self.dataset_name}: {len(labels)} class labels need --adapt-output (configured output={configured_output})"
                )
            y_train = np.searchsorted(labels, y_train)
            y_test = np.searchsorted(labels, y_test)
            runtime_output = (
                len(labels) if len(labels) > configured_output else configured_output
            )
        elif self.class_policy == "strict":
            try:
                valid = all(
                    float(label).is_integer() and 0 <= int(label) < configured_output
                    for label in labels
                )
            except (ValueError, TypeError, OverflowError):
                valid = False
            if not valid:
                raise ValueError(
                    f"{self.dataset_name}: class labels {labels.tolist()} are outside 0..{configured_output - 1}; use --class-policy fit-labels and if needed --adapt-output"
                )
            runtime_output = configured_output
        else:
            raise ValueError(f"Unknown class policy: {self.class_policy}")
        self.class_metadata = {
            "policy": self.class_policy,
            "original_labels": labels.tolist(),
            "encoded_labels": list(range(len(labels)))
            if self.class_policy == "fit-labels"
            else labels.tolist(),
            "configured_output_dim": configured_output,
            "runtime_output_dim": runtime_output,
            "output_adapted": runtime_output != configured_output,
        }
        return y_train, y_test

    def train_all_variants(self):
        """
        Запускает обучение для всех трёх типов персептронов: "no", "sure", "huge".
        Возвращает словарь с результатами обучения для каждого типа.
        """
        for model_type in ["no", "sure", "huge"]:
            train_result = self._train_one_variant(model_type)
            print(f"Training for {model_type} approximation result: {train_result}")
            self.trained_results[model_type] = train_result

        return self.trained_results

    def _variant_model(self, model_type):
        model = create_model(
            self.dataset_name,
            model_type,
            profile=self.profile,
            output_dim=(
                self.class_metadata["runtime_output_dim"]
                if self.class_metadata and self.class_metadata["output_adapted"]
                else None
            ),
        ).to(self.device)
        if self.hessian_mode == "dense":
            sizes = [
                sum(p.numel() for p in layer.parameters())
                for layer, _ in chunkify_model_with_activations(model)
            ]
            if any(size > self.dense_max_parameters for size in sizes):
                raise ValueError(
                    f"Dense Hessian parameter limit {self.dense_max_parameters} exceeded: {sizes}"
                )
        return model

    def _train_one_variant(self, model_type: str) -> bool:
        """Train one variant and save numerical measurements after the selected updates."""
        model = self._variant_model(model_type)
        print(self.device)
        optimizer = self.optimizer_cls(model.parameters(), **self.optimizer_args)

        save_dir = os.path.join(self.output_dir, self.dataset_name, model_type)
        os.makedirs(save_dir, exist_ok=True)
        log_path = os.path.join(save_dir, "logs.log")

        with open(log_path, "a", encoding="utf-8") as log_f:
            iteration_count = 0

            train_iter = iter(self.train_loader)
            for _ in range(1 if self.smoke else self.iterations):
                try:
                    batch_x, batch_y = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    batch_x, batch_y = next(train_iter)

                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                measure = (iteration_count + 1) % 50 == 0 or self.smoke
                loss, grads = self._training_step(
                    model, optimizer, batch_x, batch_y, measure
                )

                iteration_count += 1
                test_metrics = self._evaluate_after_update(model, measure)

                if loss.item() < 1e-2 and not self.smoke:
                    print(f"Loss is too low ({loss.item():.4f}), stopping training.")
                    return True

                self._log_step(log_f, iteration_count, model_type, loss, test_metrics)
                if measure:
                    print(f"Saving model data at iteration {iteration_count}")
                    log_f.write(f"Saving model data at iteration {iteration_count}\n")
                    self.save_model_data(
                        model,
                        batch_x,
                        grads,
                        test_metrics,
                        loss,
                        save_dir,
                        iteration_count,
                    )

                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()

                if iteration_count >= 900 and model_type != "sure":
                    break

        return False

    def _log_step(self, log_f, iteration_count, model_type, loss, test_metrics):
        log_line = (
            f"Iter {iteration_count} | "
            f"Dataset: {self.dataset_name} | "
            f"Model type: {model_type} | "
            f"Loss: {loss.item():.4f} | "
            + " | ".join([f"{k}: {v:.4f}" for k, v in test_metrics.items()])
        )
        log_f.write(log_line + "\n")
        print(log_line)

    def _evaluate_after_update(self, model, measure):
        """Evaluate selected updates before the early-stop and save decisions."""
        metrics = self.evaluate(model) if measure else {}
        model.train()
        return metrics

    def _training_step(self, model, optimizer, batch_x, batch_y, measure):
        """Update parameters, retaining checkpoint gradients from before the step."""
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = self._batch_loss(preds, batch_y)
        loss.backward()
        grads = extract_gradients_by_layer(model) if measure else {}

        optimizer.step()
        return loss, grads

    def _batch_loss(self, predictions, targets):
        if self.dataset_type != "regression":
            return self.loss_fn(predictions, targets)
        if self.regression_loss == "all-pairs":
            matrix, target_matrix = torch.broadcast_tensors(predictions, targets)
            return self.loss_fn(matrix, target_matrix)

        return self.loss_fn(predictions.view(-1), targets)

    def save_model_data(
        self,
        model: nn.Module,
        input: torch.Tensor,
        grads: Dict[str, torch.Tensor],
        test_metrics: Dict[str, float],
        loss: torch.Tensor,
        save_dir: str,
        iteration_count: int,
    ) -> None:
        layers = measure_snapshot(model, input, grads, hessian_mode=self.hessian_mode)
        write_snapshot(
            layers,
            profile=self.profile,
            regression_loss=self.regression_loss,
            dataset_type=self.dataset_type,
            class_metadata=self.class_metadata,
            hessian_mode=self.hessian_mode,
            iteration=iteration_count,
            scores=test_metrics,
            loss=loss,
            save_dir=save_dir,
        )
        model = model.to(self.device)

    @abstractmethod
    def evaluate(self, model: nn.Module) -> Dict[str, float]:
        """
        Оценивает модель на self.test_loader, считает метрики и возвращает словарь
        { "metric_name": value, ... }.
        Определяется в наследниках (ClassificationTrainer и RegressionTrainer).
        """
        pass


class ClassificationTrainer(Trainer):
    def __init__(self, dataset_name: str, batch_size: int, **kwargs):
        super().__init__(
            dataset_name, "classification", batch_size=batch_size, **kwargs
        )

    def evaluate(self, model: nn.Module) -> Dict[str, float]:
        model.eval()
        prediction_batches: list[np.ndarray] = []
        target_batches: list[np.ndarray] = []

        with torch.no_grad():
            for bx, by in self.test_loader:
                bx = bx.to(self.device)
                by = by.to(self.device)

                logits = model(bx)  # (batch, num_classes)
                pred_labels = torch.argmax(logits, dim=1)
                prediction_batches.append(pred_labels.cpu().numpy())
                target_batches.append(by.cpu().numpy())

        all_preds = np.concatenate(prediction_batches)
        all_trues = np.concatenate(target_batches)

        return {
            "Accuracy": accuracy_score(all_trues, all_preds),
            "Precision": precision_score(
                all_trues, all_preds, average="macro", zero_division=0
            ),
            "Recall": recall_score(
                all_trues, all_preds, average="macro", zero_division=0
            ),
            "F1": f1_score(all_trues, all_preds, average="macro", zero_division=0),
            "AUC": self._classification_auc(model, all_trues),
        }

    def _classification_auc(self, model, labels):
        # Binary AUC uses class-1 scores in a separate pass; multiclass AUC is not measured.
        if len(np.unique(labels)) != 2:
            return 0.0

        scores = []
        with torch.no_grad():
            for inputs, _ in self.test_loader:
                logits = model(inputs.to(self.device))
                scores.append(logits[:, 1].cpu().numpy())

        fpr, tpr, _ = roc_curve(labels, np.concatenate(scores), pos_label=1)
        return auc(fpr, tpr)


class RegressionTrainer(Trainer):
    def __init__(self, dataset_name: str, batch_size: int, **kwargs):
        super().__init__(dataset_name, "regression", batch_size=batch_size, **kwargs)

    def evaluate(self, model: nn.Module) -> Dict[str, float]:
        model.eval()
        prediction_batches: list[np.ndarray] = []
        target_batches: list[np.ndarray] = []

        with torch.no_grad():
            for bx, by in self.test_loader:
                bx = bx.to(self.device)
                by = by.to(self.device)

                preds = model(bx)  # (batch, 1)
                # Сгладим в вектор
                preds = preds.view(-1).cpu().numpy()
                prediction_batches.append(preds)

                true_vals = by.view(-1).cpu().numpy()
                target_batches.append(true_vals)

        all_preds = np.concatenate(prediction_batches)
        all_trues = np.concatenate(target_batches)

        # Метрики регрессии
        r2 = r2_score(all_trues, all_preds)
        mae = mean_absolute_error(all_trues, all_preds)
        mse = mean_squared_error(all_trues, all_preds)
        rmse = np.sqrt(mse)

        metrics_dict = {"R2": r2, "MAE": mae, "RMSE": rmse}
        return metrics_dict
