"""Tests for the training engine and gradient accumulation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mlopt.checkpoint import load_checkpoint
from mlopt.model import MLP
from mlopt.training import (
    TrainingConfig,
    create_optimizer,
    evaluate,
    fit,
    train_one_epoch,
)


def _make_loader(n_samples: int = 32, batch_size: int = 8, seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, 64, generator=generator)
    y = torch.randint(0, 10, (n_samples,), generator=generator, dtype=torch.int64)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def test_training_config_validation():
    config = TrainingConfig(epochs=2, batch_size=16, learning_rate=0.01, gradient_accumulation_steps=4)
    assert config.effective_batch_size == 64
    assert config.to_dict()["epochs"] == 2

    with pytest.raises(ValueError):
        TrainingConfig(epochs=0)
    with pytest.raises(ValueError):
        TrainingConfig(batch_size=0)
    with pytest.raises(ValueError):
        TrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        TrainingConfig(learning_rate=float("nan"))
    with pytest.raises(ValueError):
        TrainingConfig(weight_decay=-0.1)
    with pytest.raises(ValueError):
        TrainingConfig(optimizer="rmsprop")
    with pytest.raises(ValueError):
        TrainingConfig(gradient_accumulation_steps=0)
    with pytest.raises(ValueError):
        TrainingConfig(seed=-1)
    with pytest.raises(ValueError):
        TrainingConfig(device="")


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_training_config_rejects_non_finite_values(invalid_value):
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingConfig(learning_rate=invalid_value)
    with pytest.raises(ValueError, match="weight_decay"):
        TrainingConfig(weight_decay=invalid_value)


def test_create_optimizer_types():
    model = MLP(hidden_dims=[8])
    adam = create_optimizer(model, TrainingConfig(optimizer="adam"))
    sgd = create_optimizer(model, TrainingConfig(optimizer="sgd"))
    assert isinstance(adam, torch.optim.Adam)
    assert isinstance(sgd, torch.optim.SGD)


def test_train_one_epoch_returns_finite_loss_and_accuracy():
    torch.manual_seed(0)
    model = MLP(hidden_dims=[16])
    config = TrainingConfig(epochs=1, batch_size=8, seed=0)
    optimizer = create_optimizer(model, config)
    criterion = nn.CrossEntropyLoss()
    loader = _make_loader(n_samples=32, batch_size=8)
    metrics = train_one_epoch(model, loader, optimizer, criterion, "cpu")
    assert set(metrics) >= {"loss", "accuracy", "samples", "duration_s"}
    assert metrics["samples"] == 32
    assert metrics["loss"] >= 0.0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["duration_s"] > 0.0
    for parameter in model.parameters():
        assert torch.isfinite(parameter).all()


def test_evaluate_returns_finite_metrics():
    torch.manual_seed(0)
    model = MLP(hidden_dims=[16])
    loader = _make_loader(n_samples=24, batch_size=8)
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), "cpu")
    assert metrics["samples"] == 24
    assert metrics["loss"] > 0.0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["duration_s"] > 0.0


@pytest.mark.parametrize(
    ("n_samples", "micro_batch_size", "accum_steps"),
    [(32, 8, 4), (30, 8, 4), (16, 4, 4)],
)
def test_gradient_accumulation_matches_large_batch(n_samples, micro_batch_size, accum_steps):
    torch.manual_seed(7)
    model_full = MLP(hidden_dims=[16])
    model_accum = MLP(hidden_dims=[16])
    model_accum.load_state_dict(model_full.state_dict())

    config = TrainingConfig(epochs=1, batch_size=n_samples, learning_rate=1e-3)
    optimizer_full = create_optimizer(model_full, config)
    optimizer_accum = create_optimizer(model_accum, config)
    criterion = nn.CrossEntropyLoss()

    loader_full = _make_loader(n_samples=n_samples, batch_size=n_samples, seed=11)
    loader_accum = _make_loader(n_samples=n_samples, batch_size=micro_batch_size, seed=11)

    metrics_full = train_one_epoch(model_full, loader_full, optimizer_full, criterion, "cpu", 1)
    metrics_accum = train_one_epoch(
        model_accum, loader_accum, optimizer_accum, criterion, "cpu", accum_steps
    )

    assert metrics_accum["loss"] == pytest.approx(metrics_full["loss"], rel=1e-5, abs=1e-6)
    assert metrics_accum["accuracy"] == metrics_full["accuracy"]
    for p_full, p_accum in zip(model_full.parameters(), model_accum.parameters(), strict=True):
        assert torch.allclose(p_full, p_accum, atol=1e-5, rtol=1e-4)


def test_non_finite_loss_raises():
    model = MLP(hidden_dims=[8])
    with torch.no_grad():
        model.network[0].weight[0, 0] = float("nan")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = _make_loader(n_samples=16, batch_size=8)
    with pytest.raises(FloatingPointError):
        train_one_epoch(model, loader, optimizer, nn.CrossEntropyLoss(), "cpu")


def test_fit_history_resume_and_checkpoint(tmp_path: Path):
    torch.manual_seed(0)
    model = MLP(hidden_dims=[12])
    train_loader = _make_loader(n_samples=32, batch_size=8, seed=1)
    val_loader = _make_loader(n_samples=16, batch_size=8, seed=2)
    checkpoint_path = tmp_path / "model.pt"

    config_first = TrainingConfig(epochs=2, batch_size=8, seed=42)
    history = fit(
        model,
        train_loader,
        val_loader,
        config_first,
        device="cpu",
        checkpoint_path=str(checkpoint_path),
        checkpoint_config={"model": model.config()},
    )
    assert history["epochs"] == [1.0, 2.0]
    assert len(history["train_loss"]) == 2
    assert len(history["val_accuracy"]) == 2
    assert all(value > 0 for value in history["train_duration_s"])
    assert all(value > 0 for value in history["epoch_duration_s"])
    assert checkpoint_path.is_file()

    payload = load_checkpoint(checkpoint_path)
    assert payload["epoch"] == 2
    assert payload["config"]["model"] == model.config()
    assert payload["history"]["val_accuracy"] == history["val_accuracy"]

    resumed_model = MLP(hidden_dims=[12])
    resumed_config = TrainingConfig(epochs=4, batch_size=8, seed=42)
    optimizer = create_optimizer(resumed_model, resumed_config)
    resumed_history = fit(
        resumed_model,
        train_loader,
        val_loader,
        resumed_config,
        device="cpu",
        optimizer=optimizer,
        start_epoch=2,
        history=payload["history"],
        checkpoint_path=str(checkpoint_path),
        checkpoint_config={"model": resumed_model.config()},
    )
    assert resumed_history["epochs"] == [1.0, 2.0, 3.0, 4.0]
    assert len(resumed_history["train_loss"]) == 4
    final_payload = load_checkpoint(checkpoint_path)
    assert final_payload["epoch"] == 4
    assert final_payload["history"]["train_loss"] == resumed_history["train_loss"]


def test_fit_rejects_invalid_start_epoch():
    model = MLP(hidden_dims=[8])
    loader = _make_loader(n_samples=16, batch_size=8)
    config = TrainingConfig(epochs=2, batch_size=8)
    with pytest.raises(ValueError):
        fit(model, loader, None, config, start_epoch=-1)
    with pytest.raises(ValueError):
        fit(model, loader, None, config, start_epoch=3)


def test_train_one_epoch_rejects_empty_loader():
    model = MLP(hidden_dims=[8])
    empty = DataLoader(TensorDataset(torch.empty(0, 64), torch.empty(0, dtype=torch.int64)), batch_size=4)
    with pytest.raises(ValueError):
        train_one_epoch(model, empty, torch.optim.SGD(model.parameters(), lr=0.01), nn.CrossEntropyLoss(), "cpu")
