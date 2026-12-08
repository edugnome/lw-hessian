"""Check real dataset splits against the configured MLPs without fitting a model."""

import numpy as np


def inspect_split(split, inputs, outputs, classification):
    x_train, x_test, y_train, y_test = map(np.asarray, split)
    for x, y in ((x_train, y_train), (x_test, y_test)):
        if x.ndim != 2 or y.shape not in ((len(x),), (len(x), 1)) or not len(x):
            raise ValueError(
                "expected a nonempty feature matrix and one target per row"
            )
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("features or targets contain nonfinite values")
    report = dict(
        train=len(x_train),
        test=len(x_test),
        input_width=x_train.shape[1],
        configured_input=inputs,
        configured_output=outputs,
    )
    if x_train.shape[1] != inputs or x_test.shape[1] != inputs:
        return {**report, "status": "input_mismatch"}
    if not classification:
        return {**report, "status": "ok" if outputs == 1 else "output_mismatch"}
    labels = np.unique(np.concatenate((y_train.ravel(), y_test.ravel())))
    if not np.array_equal(labels, np.floor(labels)):
        return {**report, "status": "noninteger_labels"}
    labels = list(map(int, labels))
    report["labels"] = labels
    if len(labels) > outputs:
        status = "more_classes_than_outputs"
    elif labels[0] < 0 or labels[-1] >= outputs:
        status = "label_encoding_mismatch"
    else:
        status = "ok"
    return {**report, "status": status}


def check_inputs(directory):
    from .datasets import prepare_dataset
    from .registry import DATASET_CONFIG
    from .architectures import DATASET_ARCHITECTURE_CONFIGS

    result = {}
    for task, group in DATASET_CONFIG.items():
        for name in group:
            config = DATASET_ARCHITECTURE_CONFIGS[name]
            try:
                report = inspect_split(
                    prepare_dataset(name, task, directory),
                    config["in"],
                    config["out"],
                    task == "classification",
                )
            except FileNotFoundError as err:
                report = {"status": "missing_file", "detail": str(err)}
            except (KeyError, ValueError, TypeError) as err:
                report = {"status": "invalid_input", "detail": str(err)}
            result[name] = {"task": task, **report}
    return result
