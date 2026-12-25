"""Tests for checkpoint saving and restoration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mlopt.checkpoint import (
    CheckpointError,
    checkpoint_metadata,
    load_checkpoint,
    save_checkpoint,
)
from mlopt.inference import load_model_from_checkpoint
from mlopt.model import MLP
from mlopt.training import TrainingConfig, create_optimizer


def _trained_model_and_optimizer() -> tuple[MLP, torch.optim.Optimizer]:
    torch.manual_seed(0)
    model = MLP(hidden_dims=[16])
    optimizer = create_optimizer(model, TrainingConfig(learning_rate=1e-3))
    x = torch.randn(8, 64)
    y = torch.randint(0, 10, (8,))
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return model, optimizer


def test_save_and_restore_model_and_optimizer(tmp_path: Path):
    model, optimizer = _trained_model_and_optimizer()
    x = torch.randn(16, 64)
    model.eval()
    with torch.no_grad():
        expected = model(x)

    checkpoint_path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=3,
        metrics={"val_accuracy": 0.9, "val_loss": 0.25},
        config={"model": model.config(), "seed": 42},
        history={"train_loss": [1.0, 0.5, 0.3]},
        extra={"note": "test"},
    )

    restored_model = MLP(hidden_dims=[16])
    restored_optimizer = create_optimizer(
        restored_model, TrainingConfig(learning_rate=1e-3)
    )
    payload = load_checkpoint(checkpoint_path, model=restored_model, optimizer=restored_optimizer)
    assert payload["epoch"] == 3
    assert payload["metrics"] == {"val_accuracy": 0.9, "val_loss": 0.25}
    assert payload["config"]["seed"] == 42
    assert payload["extra"]["note"] == "test"
    assert "rng_state" in payload
    for key in ("python", "numpy", "torch"):
        assert key in payload["rng_state"]

    restored_model.eval()
    with torch.no_grad():
        actual = restored_model(x)
    assert torch.allclose(expected, actual)
    assert torch.equal(expected.argmax(dim=1), actual.argmax(dim=1))

    for (name_a, p_a), (name_b, p_b) in zip(
        model.named_parameters(), restored_model.named_parameters(), strict=True
    ):
        assert name_a == name_b
        assert torch.equal(p_a, p_b)

    assert restored_optimizer.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()
    for key in optimizer.state_dict()["state"]:
        for state_key, state_value in optimizer.state_dict()["state"][key].items():
            if torch.is_tensor(state_value):
                assert torch.equal(state_value, restored_optimizer.state_dict()["state"][key][state_key])


def test_metadata_and_model_loader(tmp_path: Path):
    model, optimizer = _trained_model_and_optimizer()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=2,
        metrics={"val_accuracy": 0.8},
        config={"model": model.config()},
        history={"train_loss": [0.9, 0.7]},
    )
    metadata = checkpoint_metadata(path)
    assert metadata["epoch"] == 2
    assert metadata["metrics"]["val_accuracy"] == 0.8
    assert metadata["history"]["train_loss"] == [0.9, 0.7]

    loaded_model, payload = load_model_from_checkpoint(path, device="cpu")
    assert isinstance(loaded_model, MLP)
    assert not loaded_model.training
    assert payload["epoch"] == 2


def test_restore_rng_state(tmp_path: Path):
    path = tmp_path / "rng.pt"
    model = MLP(hidden_dims=[8])
    torch.manual_seed(123)
    np.random.seed(123)
    save_checkpoint(path, model=model, epoch=1)
    expected_torch = torch.rand(5)
    expected_numpy = np.random.rand(5)

    # Advance the RNG before restoring.
    torch.manual_seed(999)
    np.random.seed(999)
    load_checkpoint(path, restore_rng=True)
    assert torch.equal(torch.rand(5), expected_torch)
    assert np.allclose(np.random.rand(5), expected_numpy)


def test_load_missing_checkpoint_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")


def test_malformed_and_incompatible_checkpoints_raise(tmp_path: Path):
    bad_format = tmp_path / "bad_format.pt"
    torch.save(
        {"format_version": 999, "epoch": 1, "model_state_dict": {}},
        bad_format,
    )
    with pytest.raises(CheckpointError):
        load_checkpoint(bad_format)

    missing_fields = tmp_path / "missing_fields.pt"
    torch.save({"format_version": 1}, missing_fields)
    with pytest.raises(CheckpointError):
        load_checkpoint(missing_fields)

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_text("not a torch checkpoint", encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(corrupt)

    model, optimizer = _trained_model_and_optimizer()
    valid = tmp_path / "valid.pt"
    save_checkpoint(valid, model=model, optimizer=optimizer, epoch=1)
    other_model = MLP(hidden_dims=[32])  # different architecture
    with pytest.raises(CheckpointError):
        load_checkpoint(valid, model=other_model)

    no_optimizer = tmp_path / "no_optimizer.pt"
    save_checkpoint(no_optimizer, model=model, epoch=1)
    with pytest.raises(CheckpointError):
        load_checkpoint(no_optimizer, optimizer=optimizer)


def test_save_checkpoint_validates_inputs(tmp_path: Path):
    model = MLP(hidden_dims=[8])
    with pytest.raises(CheckpointError):
        save_checkpoint(tmp_path / "x.pt", model=model, epoch=-1)
    with pytest.raises(CheckpointError):
        save_checkpoint(tmp_path / "x.pt", model="not-a-module")  # type: ignore[arg-type]
    with pytest.raises(CheckpointError):
        save_checkpoint(tmp_path / "x.pt", model=model, optimizer="not-an-optimizer")  # type: ignore[arg-type]
