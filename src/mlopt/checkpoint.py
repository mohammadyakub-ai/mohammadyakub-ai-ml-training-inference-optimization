"""Checkpoint saving and restoration with complete training state."""

from __future__ import annotations

import datetime as _dt
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

CHECKPOINT_FORMAT_VERSION = 1


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be saved or restored."""


def _capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch RNG states for reproducibility."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    metrics: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    history: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save complete training state to a checkpoint file.

    The checkpoint contains model and optimizer state dictionaries, completed
    epoch count, metrics, configuration, training history, RNG states, and
    arbitrary extra metadata.

    Args:
        path: Destination file path.
        model: Model whose ``state_dict`` is saved.
        optimizer: Optional optimizer whose state is saved.
        epoch: Number of completed epochs (used for resumption).
        metrics: Optional last-epoch metrics.
        config: Optional experiment configuration.
        history: Optional training history.
        extra: Optional extra metadata.

    Returns:
        Path to the written checkpoint.

    Raises:
        CheckpointError: If saving fails or inputs are invalid.
    """
    if not isinstance(model, nn.Module):
        raise CheckpointError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise CheckpointError(f"epoch must be a non-negative integer, got {epoch!r}")
    if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
        raise CheckpointError("optimizer must be a torch.optim.Optimizer or None")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "saved_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "metrics": metrics or {},
        "config": config or {},
        "history": history or {},
        "extra": extra or {},
        "rng_state": _capture_rng_state(),
    }

    temp_path = target.with_name(target.name + ".tmp")
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, target)
    except OSError as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise CheckpointError(f"Failed to save checkpoint to {target}: {exc}") from exc
    return target


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint and optionally restore model/optimizer state.

    Args:
        path: Checkpoint file path.
        model: Optional model to populate from the checkpoint.
        optimizer: Optional optimizer to populate from the checkpoint.
        map_location: Device location for restored tensors.
        restore_rng: If True, restore Python, NumPy, and PyTorch RNG states.

    Returns:
        The full checkpoint payload dictionary.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        CheckpointError: If the checkpoint is malformed or incompatible with
            the provided model or optimizer.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except Exception as exc:  # torch.load can raise several exception classes
        raise CheckpointError(f"Failed to read checkpoint {checkpoint_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise CheckpointError("Checkpoint payload must be a dictionary")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            f"Unsupported checkpoint format_version: {payload.get('format_version')!r}"
        )
    if "model_state_dict" not in payload or "epoch" not in payload:
        raise CheckpointError("Checkpoint is missing required fields")

    if model is not None:
        try:
            model.load_state_dict(payload["model_state_dict"])
        except (RuntimeError, ValueError) as exc:
            raise CheckpointError(f"Model state dict does not match checkpoint: {exc}") from exc

    if optimizer is not None:
        if payload.get("optimizer_state_dict") is None:
            raise CheckpointError("Checkpoint does not contain optimizer state")
        try:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        except (ValueError, KeyError, RuntimeError) as exc:
            raise CheckpointError(f"Optimizer state dict is incompatible: {exc}") from exc

    if restore_rng:
        rng_state = payload.get("rng_state", {})
        try:
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "numpy" in rng_state:
                np.random.set_state(rng_state["numpy"])
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"])
            if "torch_cuda" in rng_state and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
        except (TypeError, ValueError, RuntimeError) as exc:
            raise CheckpointError(f"Failed to restore RNG state: {exc}") from exc

    return payload


def checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Return checkpoint metadata from a full checkpoint load.

    The current implementation calls :func:`load_checkpoint`, so it loads the
    complete checkpoint payload (including model tensors) before extracting the
    metadata fields.

    Args:
        path: Checkpoint file path.

    Returns:
        Dictionary with epoch, metrics, config, history, and saved timestamp.
    """
    payload = load_checkpoint(path)
    return {
        "epoch": payload["epoch"],
        "metrics": payload.get("metrics", {}),
        "config": payload.get("config", {}),
        "history": payload.get("history", {}),
        "saved_at_utc": payload.get("saved_at_utc"),
    }
