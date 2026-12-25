"""Tests for the configurable MLP model."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from mlopt.model import MLP, build_model


def test_model_output_dimensions():
    model = MLP(input_dim=64, hidden_dims=[128, 64], num_classes=10)
    for batch_size in (1, 7, 32):
        x = torch.randn(batch_size, 64)
        logits = model(x)
        assert logits.shape == (batch_size, 10)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()
    assert model.count_parameters() > 0


def test_model_respects_configured_architecture():
    model = MLP(input_dim=64, hidden_dims=[32, 16, 8], num_classes=10, dropout=0.1)
    assert model.input_dim == 64
    assert model.hidden_dims == (32, 16, 8)
    linears = [module for module in model.network if isinstance(module, nn.Linear)]
    assert [layer.out_features for layer in linears] == [32, 16, 8, 10]
    assert any(isinstance(module, nn.ReLU) for module in model.network)
    assert any(isinstance(module, nn.Dropout) for module in model.network)
    x = torch.randn(5, 64)
    model.eval()
    assert model(x).shape == (5, 10)


def test_model_initialization_deterministic_with_seed():
    torch.manual_seed(123)
    model_a = MLP(hidden_dims=[32, 16])
    torch.manual_seed(123)
    model_b = MLP(hidden_dims=[32, 16])
    for pa, pb in zip(model_a.parameters(), model_b.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_model_forward_validation():
    model = MLP()
    with pytest.raises(TypeError):
        model([1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        model(torch.ones(4, 64, dtype=torch.int64))
    with pytest.raises(ValueError):
        model(torch.randn(64))
    with pytest.raises(ValueError):
        model(torch.randn(2, 3, 64))
    with pytest.raises(ValueError):
        model(torch.randn(4, 63))
    with pytest.raises(ValueError):
        model(torch.empty(0, 64))


def test_invalid_model_configuration_raises():
    with pytest.raises(ValueError):
        MLP(hidden_dims=[])
    with pytest.raises(ValueError):
        MLP(hidden_dims=[0])
    with pytest.raises(ValueError):
        MLP(hidden_dims=[16, -1])
    with pytest.raises(ValueError):
        MLP(input_dim=0)
    with pytest.raises(ValueError):
        MLP(num_classes=0)
    with pytest.raises(ValueError):
        MLP(dropout=1.0)
    with pytest.raises(ValueError):
        MLP(dropout=-0.1)
    with pytest.raises(ValueError):
        build_model("not-a-dict")  # type: ignore[arg-type]


def test_build_model_from_dict():
    model = build_model(
        {"input_dim": 64, "hidden_dims": [24, 12], "num_classes": 10, "dropout": 0.0}
    )
    assert isinstance(model, MLP)
    assert model.hidden_dims == (24, 12)
    assert model.config() == {
        "input_dim": 64,
        "hidden_dims": [24, 12],
        "num_classes": 10,
        "dropout": 0.0,
    }
