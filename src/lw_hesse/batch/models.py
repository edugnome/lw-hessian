"""Construct an MLP from its task and width profile."""

import torch.nn as nn

from .architectures import DATASET_ARCHITECTURE_CONFIGS


class DynamicMLP(nn.Module):
    """Fully connected hidden layers with optional batch normalization and a linear output."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int],
        out_features: int,
        is_classification: bool,
        activation: str,
        activation_args: dict,
        use_batchnorm: bool,
    ):
        super().__init__()
        self.is_classification = is_classification

        valid_activations = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "Tanh": nn.Tanh,
            "Sigmoid": nn.Sigmoid,
        }
        if activation not in valid_activations:
            raise ValueError(f"Неизвестная активация: {activation}")
        activation_cls = valid_activations[activation]

        layers: list[nn.Module] = []
        prev_dim = in_features

        for hdim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hdim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hdim))
            layers.append(activation_cls(**activation_args))
            prev_dim = hdim

        layers.append(nn.Linear(prev_dim, out_features))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def create_model(
    dataset_name: str,
    variant: str,
    profile: str = "configured",
    output_dim: int | None = None,
) -> nn.Module:
    """Build the requested variant using configured or observed dimensions."""
    if dataset_name not in DATASET_ARCHITECTURE_CONFIGS:
        raise ValueError(f"Неизвестный датасет: {dataset_name}")

    conf = DATASET_ARCHITECTURE_CONFIGS[dataset_name]
    if variant not in conf["hidden_layers"]:
        raise ValueError(f"Для датасета '{dataset_name}' нет варианта '{variant}'")

    hidden_dims = conf["hidden_layers"][variant]
    in_dim = conf["in"]
    out_dim = conf["out"]
    if profile == "observed":
        from .profiles import observed_profiles

        profiles = observed_profiles()
        try:
            dimensions = profiles[dataset_name][variant]
        except KeyError as exc:
            raise ValueError(
                f"No observed profile for {dataset_name} / {variant}"
            ) from exc
        in_dim, *hidden_dims, out_dim = dimensions
    elif profile != "configured":
        raise ValueError(f"Unknown profile: {profile}")
    if output_dim is not None:
        out_dim = output_dim
    is_cls = conf["type"] == "classification"

    arch_params = conf["architecture_params"]
    act_name = arch_params["activation"]
    act_args = arch_params["activation_args"]
    use_bn = arch_params["batchnorm"]

    model = DynamicMLP(
        in_features=in_dim,
        hidden_dims=hidden_dims,
        out_features=out_dim,
        is_classification=is_cls,
        activation=act_name,
        activation_args=act_args,
        use_batchnorm=use_bn,
    )
    return model
