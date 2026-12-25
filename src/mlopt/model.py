"""Configurable Multi-Layer Perceptron for the Digits dataset."""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn


class MLP(nn.Module):
    """Configurable MLP classifier with ReLU activations.

    The architecture is kept separate from training and inference logic. Hidden
    layers use Kaiming-normal initialization suited to ReLU; the output layer
    uses Xavier-uniform initialization.

    Args:
        input_dim: Number of input features (default 64).
        hidden_dims: Sizes of hidden layers (non-empty sequence).
        num_classes: Number of output classes (default 10).
        dropout: Optional dropout probability applied after each hidden ReLU.

    Raises:
        ValueError: If dimensions are invalid or dropout is outside [0, 1).
    """

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dims: Sequence[int] = (128, 64),
        num_classes: int = 10,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim!r}")
        if not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError(f"num_classes must be a positive integer, got {num_classes!r}")
        hidden_list = list(hidden_dims)
        if not hidden_list:
            raise ValueError("hidden_dims must contain at least one layer size")
        if any(not isinstance(h, int) or h <= 0 for h in hidden_list):
            raise ValueError(f"hidden_dims must contain positive integers, got {hidden_list!r}")
        if not isinstance(dropout, (int, float)) or not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")

        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_list)
        self.num_classes = num_classes
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden in self.hidden_dims:
            linear = nn.Linear(in_features, hidden)
            nn.init.kaiming_normal_(linear.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.ReLU())
            if self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            in_features = hidden

        output = nn.Linear(in_features, num_classes)
        nn.init.xavier_uniform_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Float tensor of shape ``(batch, input_dim)``.

        Returns:
            Logits of shape ``(batch, num_classes)``.

        Raises:
            TypeError: If ``x`` is not a floating-point tensor.
            ValueError: If ``x`` has an invalid rank, feature dimension, or is empty.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor input, got {type(x).__name__}")
        if not torch.is_floating_point(x):
            raise TypeError(f"Expected floating-point input tensor, got {x.dtype}")
        if x.ndim != 2:
            raise ValueError(f"Expected 2-D input of shape (batch, {self.input_dim}), got {tuple(x.shape)}")
        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {x.shape[1]}")
        if x.shape[0] == 0:
            raise ValueError("Input batch must not be empty")
        return self.network(x)

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary describing this model."""
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "num_classes": self.num_classes,
            "dropout": self.dropout,
        }


def build_model(model_config: dict[str, Any] | None = None) -> MLP:
    """Build an :class:`MLP` from a configuration dictionary.

    Args:
        model_config: Optional dictionary with ``input_dim``, ``hidden_dims``,
            ``num_classes``, and ``dropout`` keys.

    Returns:
        Initialized :class:`MLP` instance.

    Raises:
        ValueError: If configuration values are invalid.
    """
    cfg = model_config or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"model_config must be a dictionary, got {type(cfg).__name__}")
    return MLP(
        input_dim=int(cfg.get("input_dim", 64)),
        hidden_dims=list(cfg.get("hidden_dims", [128, 64])),
        num_classes=int(cfg.get("num_classes", 10)),
        dropout=float(cfg.get("dropout", 0.0)),
    )
