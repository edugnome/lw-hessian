import numpy as np
import pytest

from lw_hesse.batch.inputs import inspect_split


@pytest.mark.parametrize(
    ("labels", "status"),
    [
        ([0, 1, 0, 1], "ok"),
        ([0, 2, 0, 2], "label_encoding_mismatch"),
        ([0, 1, 2, 3], "more_classes_than_outputs"),
    ],
)
def test_class_compatibility(labels, status):
    x = np.ones((2, 5))
    result = inspect_split((x, x, labels[:2], labels[2:]), 5, 2, True)
    assert result["status"] == status and result["labels"] == sorted(set(labels))
