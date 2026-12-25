"""Dataset loading, deterministic splitting, normalization, and DataLoaders.

The Scikit-learn Digits dataset (1797 samples, 64 features, 10 classes) is
loaded and split into stratified train/validation/test partitions. Features are
normalized by the known pixel maximum (16.0) so that no validation or test
statistics are used for preprocessing, eliminating data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

FEATURE_DIM = 64
NUM_CLASSES = 10
PIXEL_SCALE = 16.0


@dataclass(frozen=True)
class DataSplit:
    """Container for normalized train/validation/test tensors and indices.

    Attributes:
        x_train: Training features, shape ``(n_train, 64)``, float32.
        y_train: Training labels, shape ``(n_train,)``, int64.
        x_val: Validation features.
        y_val: Validation labels.
        x_test: Test features.
        y_test: Test labels.
        train_indices: Original dataset indices used for training.
        val_indices: Original dataset indices used for validation.
        test_indices: Original dataset indices used for testing.
    """

    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray

    @property
    def feature_dim(self) -> int:
        """Number of input features."""
        return int(self.x_train.shape[1])

    @property
    def num_classes(self) -> int:
        """Number of target classes."""
        return NUM_CLASSES


def load_digits_split(
    seed: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.2,
    normalize: bool = True,
) -> DataSplit:
    """Load Digits and create deterministic stratified train/val/test splits.

    The test split is ``test_size`` of the full dataset. The validation split is
    ``val_size`` of the remaining train+validation data. Splitting is stratified
    by class label and deterministic for a given seed.

    Args:
        seed: Random state used for splitting.
        test_size: Fraction of the full dataset reserved for testing.
        val_size: Fraction of the remaining data reserved for validation.
        normalize: If True, divide pixel values by 16.0 to scale to [0, 1].

    Returns:
        A :class:`DataSplit` with float32 features, int64 labels, and split indices.

    Raises:
        ValueError: If split fractions are invalid or expected dataset
            dimensions do not match.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    if not 0.0 < val_size < 1.0:
        raise ValueError(f"val_size must be in (0, 1), got {val_size}")

    digits = load_digits()
    features = np.asarray(digits.data, dtype=np.float32)
    targets = np.asarray(digits.target, dtype=np.int64)
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected Digits features of shape (n, {FEATURE_DIM}), got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("Digits dataset contains non-finite feature values")

    if normalize:
        features = features / PIXEL_SCALE

    indices = np.arange(features.shape[0])
    idx_train_val, idx_test = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=targets,
    )
    idx_train, idx_val = train_test_split(
        idx_train_val,
        test_size=val_size,
        random_state=seed,
        stratify=targets[idx_train_val],
    )

    def _tensor_subset(x: np.ndarray, y: np.ndarray, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x_tensor = torch.from_numpy(np.ascontiguousarray(x[idx])).to(torch.float32)
        y_tensor = torch.from_numpy(np.ascontiguousarray(y[idx])).to(torch.int64)
        return x_tensor, y_tensor

    x_train, y_train = _tensor_subset(features, targets, idx_train)
    x_val, y_val = _tensor_subset(features, targets, idx_val)
    x_test, y_test = _tensor_subset(features, targets, idx_test)

    return DataSplit(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        train_indices=idx_train.copy(),
        val_indices=idx_val.copy(),
        test_indices=idx_test.copy(),
    )


def make_dataloaders(
    split: DataSplit,
    batch_size: int,
    train_shuffle: bool = True,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create configurable PyTorch DataLoaders for all splits.

    Args:
        split: Dataset split returned by :func:`load_digits_split`.
        batch_size: Mini-batch size (must be positive).
        train_shuffle: Whether to shuffle the training loader.
        seed: Seed for the training loader's shuffling generator.
        num_workers: DataLoader worker count (must be non-negative).

    Returns:
        Tuple of ``(train_loader, val_loader, test_loader)``.

    Raises:
        ValueError: If ``batch_size`` is not positive or ``num_workers`` is negative.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError(f"num_workers must be a non-negative integer, got {num_workers!r}")

    train_dataset = TensorDataset(split.x_train, split.y_train)
    val_dataset = TensorDataset(split.x_val, split.y_val)
    test_dataset = TensorDataset(split.x_test, split.y_test)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        generator=generator if train_shuffle else None,
        num_workers=num_workers,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def validate_tensor_batch(x: torch.Tensor, y: torch.Tensor) -> None:
    """Validate feature/label batch shapes and dtypes.

    Args:
        x: Feature batch of shape ``(batch, 64)``, float32.
        y: Label batch of shape ``(batch,)``, int64.

    Raises:
        TypeError: If dtypes are unexpected.
        ValueError: If shapes are inconsistent or out of range.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("x and y must be torch.Tensor instances")
    if x.dtype != torch.float32:
        raise TypeError(f"Expected float32 features, got {x.dtype}")
    if y.dtype != torch.int64:
        raise TypeError(f"Expected int64 labels, got {y.dtype}")
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected features of shape (N, {FEATURE_DIM}), got {tuple(x.shape)}")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"Expected labels of shape ({x.shape[0]},), got {tuple(y.shape)}")
    if x.numel() > 0:
        if not torch.isfinite(x).all():
            raise ValueError("Feature batch contains NaN or Inf values")
        if int(y.min()) < 0 or int(y.max()) >= NUM_CLASSES:
            raise ValueError(f"Labels must be in [0, {NUM_CLASSES - 1}]")


def data_config_from_dict(config: dict[str, Any]) -> dict[str, Any]:
    """Extract and validate data configuration fields.

    Args:
        config: Full configuration dictionary.

    Returns:
        Dictionary with ``test_size``, ``val_size``, ``normalize``, ``num_workers``.
    """
    data_cfg = config.get("data", {}) or {}
    return {
        "test_size": float(data_cfg.get("test_size", 0.2)),
        "val_size": float(data_cfg.get("val_size", 0.2)),
        "normalize": bool(data_cfg.get("normalize", True)),
        "num_workers": int(data_cfg.get("num_workers", 0)),
    }
