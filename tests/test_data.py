"""Tests for dataset loading, splitting, and DataLoaders."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mlopt.data import (
    FEATURE_DIM,
    NUM_CLASSES,
    load_digits_split,
    make_dataloaders,
    validate_tensor_batch,
)


@pytest.fixture(scope="module")
def split():
    return load_digits_split(seed=42, test_size=0.2, val_size=0.2, normalize=True)


def test_split_shapes_dtypes_and_normalization(split):
    assert split.x_train.dtype == torch.float32
    assert split.y_train.dtype == torch.int64
    assert split.x_train.shape[1] == FEATURE_DIM
    assert split.x_val.shape[1] == FEATURE_DIM
    assert split.x_test.shape[1] == FEATURE_DIM
    assert split.x_train.shape[0] + split.x_val.shape[0] + split.x_test.shape[0] == 1797
    assert split.x_train.shape[0] == split.y_train.shape[0]
    assert split.x_val.shape[0] == split.y_val.shape[0]
    assert split.x_test.shape[0] == split.y_test.shape[0]
    assert split.feature_dim == 64
    assert split.num_classes == NUM_CLASSES
    for tensor in (split.x_train, split.x_val, split.x_test):
        assert torch.isfinite(tensor).all()
        assert float(tensor.min()) >= 0.0
        assert float(tensor.max()) <= 1.0
    for targets in (split.y_train, split.y_val, split.y_test):
        assert int(targets.min()) >= 0
        assert int(targets.max()) < NUM_CLASSES


def test_split_is_deterministic_and_disjoint(split):
    repeated = load_digits_split(seed=42, test_size=0.2, val_size=0.2, normalize=True)
    assert np.array_equal(split.train_indices, repeated.train_indices)
    assert np.array_equal(split.val_indices, repeated.val_indices)
    assert np.array_equal(split.test_indices, repeated.test_indices)
    assert torch.equal(split.x_train, repeated.x_train)
    assert torch.equal(split.y_test, repeated.y_test)

    train_set = set(split.train_indices.tolist())
    val_set = set(split.val_indices.tolist())
    test_set = set(split.test_indices.tolist())
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(range(1797))

    different_seed = load_digits_split(seed=7, test_size=0.2, val_size=0.2, normalize=True)
    assert not np.array_equal(split.test_indices, different_seed.test_indices)


def test_split_is_stratified(split):
    for targets in (split.y_train, split.y_val, split.y_test):
        assert set(targets.tolist()) == set(range(NUM_CLASSES))


def test_normalization_can_be_disabled():
    raw = load_digits_split(seed=42, normalize=False)
    assert float(raw.x_train.max()) > 1.0
    assert float(raw.x_train.min()) >= 0.0


def test_invalid_split_parameters_raise():
    with pytest.raises(ValueError):
        load_digits_split(test_size=0.0)
    with pytest.raises(ValueError):
        load_digits_split(test_size=1.2)
    with pytest.raises(ValueError):
        load_digits_split(val_size=-0.1)


def test_dataloaders_reproducible_shuffle(split):
    train_a, val_a, test_a = make_dataloaders(split, batch_size=32, seed=42)
    train_b, _, _ = make_dataloaders(split, batch_size=32, seed=42)
    assert list(val_a)[0][0].shape[0] <= 32
    assert list(test_a)[0][0].shape[0] <= 32

    batches_a = [x for x, _ in train_a]
    batches_b = [x for x, _ in train_b]
    assert len(batches_a) == len(batches_b)
    for xa, xb in zip(batches_a, batches_b, strict=True):
        assert torch.equal(xa, xb)
    total_samples = sum(x.shape[0] for x in batches_a)
    assert total_samples == split.x_train.shape[0]


def test_dataloaders_validation_and_test_not_shuffled(split):
    _, val_a, test_a = make_dataloaders(split, batch_size=16, seed=42)
    _, val_b, test_b = make_dataloaders(split, batch_size=16, seed=42)
    for (xa, _), (xb, _) in zip(val_a, val_b, strict=True):
        assert torch.equal(xa, xb)
    for (xa, _), (xb, _) in zip(test_a, test_b, strict=True):
        assert torch.equal(xa, xb)


def test_invalid_dataloader_parameters_raise(split):
    with pytest.raises(ValueError):
        make_dataloaders(split, batch_size=0)
    with pytest.raises(ValueError):
        make_dataloaders(split, batch_size=-4)
    with pytest.raises(ValueError):
        make_dataloaders(split, batch_size=16, num_workers=-1)


def test_validate_tensor_batch_rejects_invalid_inputs():
    x = torch.randn(4, 64)
    y = torch.randint(0, 10, (4,), dtype=torch.int64)
    validate_tensor_batch(x, y)

    with pytest.raises(TypeError):
        validate_tensor_batch(x.double(), y)
    with pytest.raises(TypeError):
        validate_tensor_batch(x, y.to(torch.int32))
    with pytest.raises(ValueError):
        validate_tensor_batch(torch.randn(4, 63), y)
    with pytest.raises(ValueError):
        validate_tensor_batch(x, torch.randint(0, 10, (3,), dtype=torch.int64))
    with pytest.raises(ValueError):
        validate_tensor_batch(x, torch.full((4,), 10, dtype=torch.int64))
    bad = x.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        validate_tensor_batch(bad, y)
    with pytest.raises(TypeError):
        validate_tensor_batch("not-a-tensor", y)  # type: ignore[arg-type]
