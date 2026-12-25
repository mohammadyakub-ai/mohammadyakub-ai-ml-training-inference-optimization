"""Reusable PyTorch training and validation engine."""

from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from mlopt.checkpoint import save_checkpoint
from mlopt.data import validate_tensor_batch

logger = logging.getLogger(__name__)

SUPPORTED_OPTIMIZERS = ("adam", "sgd")


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for model training.

    Attributes:
        epochs: Number of total training epochs (positive).
        batch_size: Mini-batch size used by data loaders (positive).
        learning_rate: Optimizer learning rate (positive, finite).
        weight_decay: L2 regularization coefficient (non-negative, finite).
        optimizer: Optimizer name, ``"adam"`` or ``"sgd"``.
        gradient_accumulation_steps: Number of micro-batches per optimizer step.
        seed: Random seed used for reproducibility.
        device: Device specification (``"auto"``, ``"cpu"``, ``"cuda"``, ...).
    """

    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"
    gradient_accumulation_steps: int = 1
    seed: int = 42
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not isinstance(self.epochs, int) or isinstance(self.epochs, bool) or self.epochs < 1:
            raise ValueError(f"epochs must be a positive integer, got {self.epochs!r}")
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size!r}")
        if not isinstance(self.learning_rate, (int, float)) or isinstance(self.learning_rate, bool):
            raise ValueError(f"learning_rate must be numeric, got {self.learning_rate!r}")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive and finite, got {self.learning_rate!r}")
        if not isinstance(self.weight_decay, (int, float)) or isinstance(self.weight_decay, bool):
            raise ValueError(f"weight_decay must be numeric, got {self.weight_decay!r}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative and finite, got {self.weight_decay!r}")
        if not isinstance(self.optimizer, str) or self.optimizer.lower() not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {SUPPORTED_OPTIMIZERS}, got {self.optimizer!r}"
            )
        if (
            not isinstance(self.gradient_accumulation_steps, int)
            or isinstance(self.gradient_accumulation_steps, bool)
            or self.gradient_accumulation_steps < 1
        ):
            raise ValueError(
                "gradient_accumulation_steps must be a positive integer, "
                f"got {self.gradient_accumulation_steps!r}"
            )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(f"device must be a non-empty string, got {self.device!r}")

    @property
    def effective_batch_size(self) -> int:
        """Effective batch size after gradient accumulation."""
        return self.batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of the configuration."""
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        config: dict[str, Any],
        default_device: str = "cpu",
        default_seed: int = 42,
    ) -> "TrainingConfig":
        """Build a :class:`TrainingConfig` from a configuration dictionary.

        Args:
            config: Dictionary containing training keys.
            default_device: Device used when ``device`` is not specified.
            default_seed: Seed used when ``seed`` is not specified.

        Returns:
            Validated :class:`TrainingConfig`.

        Raises:
            ValueError: If config is not a dictionary or contains invalid values.
        """
        if not isinstance(config, dict):
            raise ValueError(f"training config must be a dictionary, got {type(config).__name__}")
        return cls(
            epochs=int(config.get("epochs", 20)),
            batch_size=int(config.get("batch_size", 64)),
            learning_rate=float(config.get("learning_rate", 1e-3)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            optimizer=str(config.get("optimizer", "adam")),
            gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
            seed=int(config.get("seed", default_seed)),
            device=str(config.get("device", default_device)),
        )


def create_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """Create the configured optimizer for ``model``.

    Adam uses default PyTorch betas; SGD is plain SGD without momentum.

    Args:
        model: Model whose parameters are optimized.
        config: Training configuration.

    Returns:
        Optimizer instance.

    Raises:
        ValueError: If the optimizer name is unsupported.
    """
    optimizer_name = config.optimizer.lower()
    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=float(config.learning_rate),
            weight_decay=float(config.weight_decay),
        )
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=float(config.learning_rate),
            weight_decay=float(config.weight_decay),
        )
    raise ValueError(f"Unsupported optimizer: {config.optimizer!r}")


def _move_batch(x: torch.Tensor, y: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate a batch and move it to the target device."""
    validate_tensor_batch(x, y)
    return x.to(device, non_blocking=False), y.to(device, non_blocking=False)


def _check_finite_parameters(model: nn.Module) -> None:
    """Raise FloatingPointError if any model parameter is NaN or Inf."""
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(f"Non-finite parameter detected: {name}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str | torch.device,
    gradient_accumulation_steps: int = 1,
) -> dict[str, float]:
    """Train for one epoch with optional gradient accumulation.

    Accumulation is sample-weighted for exact equivalence to a single large
    batch: each micro-batch contributes its summed loss gradient, and the
    accumulated gradient is divided by the number of samples in the group
    before the optimizer step. This remains exact for a partial final group.

    Args:
        model: Model to train.
        loader: Training data loader (must yield at least one batch).
        optimizer: Optimizer used for updates.
        criterion: Loss function (expected to return per-sample mean loss).
        device: Target device.
        gradient_accumulation_steps: Number of micro-batches per optimizer step.

    Returns:
        Dictionary with ``loss``, ``accuracy``, ``samples``, and ``duration_s``.

    Raises:
        ValueError: If the loader is empty or accumulation steps are invalid.
        FloatingPointError: If loss or parameters become non-finite.
        RuntimeError: If batches do not conform to the dataset schema.
    """
    if not isinstance(gradient_accumulation_steps, int) or gradient_accumulation_steps < 1:
        raise ValueError(
            f"gradient_accumulation_steps must be a positive integer, got {gradient_accumulation_steps!r}"
        )
    resolved_device = torch.device(device)
    model.train()
    model.to(resolved_device)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    optimizer.zero_grad(set_to_none=True)
    group_count = 0
    group_samples = 0
    start_time = time.perf_counter()

    for step, (x, y) in enumerate(loader):
        x, y = _move_batch(x, y, resolved_device)
        logits = model(x)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss encountered: {loss.item()}")
        batch_size = x.shape[0]

        # Scale the mean loss by the batch size to accumulate the summed loss.
        (loss * batch_size).backward()
        group_count += 1
        group_samples += batch_size

        is_last_batch = step == len(loader) - 1
        if group_count == gradient_accumulation_steps or is_last_batch:
            inv_samples = 1.0 / float(group_samples)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(inv_samples)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            group_count = 0
            group_samples = 0

        preds = logits.detach().argmax(dim=1)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((preds == y).sum().item())
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training DataLoader produced no samples; cannot train")

    _check_finite_parameters(model)
    elapsed = time.perf_counter() - start_time
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
        "duration_s": elapsed,
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str | torch.device,
) -> dict[str, float]:
    """Evaluate a model on a data loader.

    Args:
        model: Model to evaluate.
        loader: Data loader yielding validated feature/label batches.
        criterion: Loss function.
        device: Target device.

    Returns:
        Dictionary with ``loss``, ``accuracy``, ``samples``, and ``duration_s``.

    Raises:
        ValueError: If the loader is empty.
        FloatingPointError: If loss is non-finite.
    """
    resolved_device = torch.device(device)
    model.eval()
    model.to(resolved_device)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    start_time = time.perf_counter()

    with torch.no_grad():
        for x, y in loader:
            x, y = _move_batch(x, y, resolved_device)
            logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite evaluation loss encountered: {loss.item()}")
            preds = logits.argmax(dim=1)
            batch_size = x.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_correct += int((preds == y).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader produced no samples")
    elapsed = time.perf_counter() - start_time
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
        "duration_s": elapsed,
    }


def _empty_history() -> dict[str, list[float]]:
    """Create an empty training history structure."""
    return {
        "epochs": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "epoch_duration_s": [],
        "train_duration_s": [],
        "val_duration_s": [],
    }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    config: TrainingConfig,
    device: str | torch.device | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    start_epoch: int = 0,
    history: dict[str, list[float]] | None = None,
    checkpoint_path: str | None = None,
    checkpoint_config: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Run training and validation for the configured number of epochs.

    Saves a complete checkpoint after every epoch when ``checkpoint_path`` is
    provided. ``start_epoch`` is the number of already-completed epochs; the
    loop trains epochs ``start_epoch + 1 .. config.epochs``.

    Args:
        model: Model to train.
        train_loader: Training loader.
        val_loader: Optional validation loader.
        config: Training configuration.
        device: Optional device override; defaults to ``config.device``.
        optimizer: Optional pre-built optimizer.
        start_epoch: Number of epochs already completed before this call.
        history: Optional history to resume (copied, not mutated).
        checkpoint_path: Optional path for per-epoch checkpoints.
        checkpoint_config: Optional configuration stored in checkpoints.

    Returns:
        Training history dictionary with per-epoch metrics and timings.

    Raises:
        ValueError: If ``start_epoch`` is invalid.
        FloatingPointError: If loss or parameters become non-finite.
    """
    if not isinstance(start_epoch, int) or isinstance(start_epoch, bool) or start_epoch < 0:
        raise ValueError(f"start_epoch must be a non-negative integer, got {start_epoch!r}")
    if start_epoch > config.epochs:
        raise ValueError(f"start_epoch ({start_epoch}) cannot exceed config.epochs ({config.epochs})")

    resolved_device = torch.device(device if device is not None else config.device)
    model.to(resolved_device)
    if optimizer is None:
        optimizer = create_optimizer(model, config)
    criterion = nn.CrossEntropyLoss()

    result_history: dict[str, list[float]] = copy.deepcopy(history) if history else _empty_history()
    for key, value in _empty_history().items():
        result_history.setdefault(key, list(value))

    for epoch in range(start_epoch + 1, config.epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            resolved_device,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
        )
        val_metrics: dict[str, float] | None = None
        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, criterion, resolved_device)
        epoch_duration = time.perf_counter() - epoch_start

        result_history["epochs"].append(float(epoch))
        result_history["train_loss"].append(train_metrics["loss"])
        result_history["train_accuracy"].append(train_metrics["accuracy"])
        result_history["epoch_duration_s"].append(epoch_duration)
        result_history["train_duration_s"].append(train_metrics["duration_s"])
        if val_metrics is not None:
            result_history["val_loss"].append(val_metrics["loss"])
            result_history["val_accuracy"].append(val_metrics["accuracy"])
            result_history["val_duration_s"].append(val_metrics["duration_s"])

        log_message = (
            "epoch %d/%d train_loss=%.6f train_acc=%.4f epoch_time=%.4fs",
            epoch,
            config.epochs,
            train_metrics["loss"],
            train_metrics["accuracy"],
            epoch_duration,
        )
        if val_metrics is not None:
            logger.info(
                log_message[0] + " val_loss=%.6f val_acc=%.4f",
                *log_message[1:],
                val_metrics["loss"],
                val_metrics["accuracy"],
            )
        else:
            logger.info(*log_message)

        if checkpoint_path is not None:
            metrics_snapshot: dict[str, Any] = {
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
            }
            if val_metrics is not None:
                metrics_snapshot["val_loss"] = val_metrics["loss"]
                metrics_snapshot["val_accuracy"] = val_metrics["accuracy"]
            save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=metrics_snapshot,
                config=checkpoint_config or {"training": config.to_dict()},
                history=result_history,
            )

    return result_history
