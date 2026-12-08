"""Layer widths, activations and normalization settings for MLPs."""

from typing import Literal, TypedDict


class LayerSettings(TypedDict):
    activation: str
    activation_args: dict[str, bool | float]
    batchnorm: bool


# Use the functional TypedDict syntax for the key "in".
Architecture = TypedDict(
    "Architecture",
    {
        "type": Literal["classification", "regression"],
        "in": int,
        "out": int,
        "hidden_layers": dict[str, list[int]],
        "architecture_params": LayerSettings,
    },
)


DATASET_ARCHITECTURE_CONFIGS: dict[str, Architecture] = {
    "CIFAR-100": {
        "type": "classification",
        "in": 3 * 32 * 32,  # 3072
        "out": 100,
        "hidden_layers": {
            "no": [128, 64, 32],
            "sure": [1024, 512, 256],
            "huge": [2048, 1024, 512],
        },
        "architecture_params": {
            "activation": "LeakyReLU",
            "activation_args": {"negative_slope": 0.01, "inplace": True},
            "batchnorm": False,
        },
    },
    "Iris": {
        "type": "classification",
        "in": 4,
        "out": 3,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Wine": {
        "type": "classification",
        "in": 13,
        "out": 3,
        "hidden_layers": {
            "no": [1, 1, 1],
            "sure": [16, 8, 4],
            "huge": [64, 32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Breast Cancer Wisconsin": {
        "type": "classification",
        "in": 30,
        "out": 2,
        "hidden_layers": {
            "no": [4, 1],
            "sure": [32, 16],
            "huge": [128, 64],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Digits": {
        "type": "classification",
        "in": 64,
        "out": 10,
        "hidden_layers": {
            "no": [4, 8, 4],
            "sure": [64, 32, 16],
            "huge": [128, 150, 64],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "SpamBase": {
        "type": "classification",
        "in": 57,
        "out": 2,
        "hidden_layers": {
            "no": [2, 4],
            "sure": [32, 16],
            "huge": [128, 64],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Classification": {
        "type": "classification",
        "in": 10,
        "out": 2,
        "hidden_layers": {
            "no": [1, 2],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Blobs": {
        "type": "classification",
        "in": 2,
        "out": 3,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Titanic Dataset": {
        "type": "classification",
        "in": 4,
        "out": 2,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Adult Income": {
        "type": "classification",
        "in": 4,
        "out": 2,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Credit Card Fraud Detection": {
        "type": "classification",
        "in": 30,
        "out": 2,
        "hidden_layers": {
            "no": [4, 1],
            "sure": [32, 16],
            "huge": [128, 64],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Biclusters": {
        "type": "classification",
        "in": 5,
        "out": 2,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Checkerboard": {
        "type": "classification",
        "in": 5,
        "out": 2,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Circles": {
        "type": "classification",
        "in": 2,
        "out": 2,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Gaussian Quantiles": {
        "type": "classification",
        "in": 2,
        "out": 2,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Hastie 10 2": {
        "type": "classification",
        "in": 10,
        "out": 2,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Moons": {
        "type": "classification",
        "in": 2,
        "out": 2,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Multilabel Classification": {
        "type": "classification",
        "in": 10,
        "out": 3,
        "hidden_layers": {
            "no": [2, 1],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Diabetes": {
        "type": "regression",
        "in": 10,
        "out": 1,
        "hidden_layers": {
            "no": [2, 1],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Energy Efficiency": {
        "type": "regression",
        "in": 9,
        "out": 1,
        "hidden_layers": {
            "no": [2, 4, 4],
            "sure": [32, 16, 8],
            "huge": [64, 32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Airfoil Self-Noise": {
        "type": "regression",
        "in": 5,
        "out": 1,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Concrete Compressive Strength": {
        "type": "regression",
        "in": 8,
        "out": 1,
        "hidden_layers": {
            "no": [2, 2],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Regression": {
        "type": "regression",
        "in": 10,
        "out": 1,
        "hidden_layers": {
            "no": [2, 2],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "House Prices Dataset": {
        "type": "regression",
        "in": 4,
        "out": 1,
        "hidden_layers": {
            "no": [2, 2],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Friedman1": {
        "type": "regression",
        "in": 10,
        "out": 1,
        "hidden_layers": {
            "no": [2, 2],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Friedman2": {
        "type": "regression",
        "in": 4,
        "out": 1,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Friedman3": {
        "type": "regression",
        "in": 4,
        "out": 1,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Low Rank Matrix": {
        "type": "regression",
        "in": 10,
        "out": 1,
        "hidden_layers": {
            "no": [4, 1],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make S Curve": {
        "type": "regression",
        "in": 3,
        "out": 1,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Sparse SPD Matrix": {
        "type": "regression",
        "in": 100,
        "out": 1,
        "hidden_layers": {
            "no": [16, 8, 4],
            "sure": [128, 64, 32],
            "huge": [512, 256, 128],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Sparse Uncorrelated": {
        "type": "regression",
        "in": 10,
        "out": 1,
        "hidden_layers": {
            "no": [4, 2],
            "sure": [16, 8],
            "huge": [64, 32],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make SPD Matrix": {
        "type": "regression",
        "in": 100,
        "out": 1,
        "hidden_layers": {
            "no": [16, 8, 4],
            "sure": [128, 64, 32],
            "huge": [512, 256, 128],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
    "Make Swiss Roll": {
        "type": "regression",
        "in": 3,
        "out": 1,
        "hidden_layers": {
            "no": [1, 1],
            "sure": [8, 4],
            "huge": [32, 16],
        },
        "architecture_params": {
            "activation": "ReLU",
            "activation_args": {"inplace": True},
            "batchnorm": False,
        },
    },
}
