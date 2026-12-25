"""Tests for inference strategies, prediction consistency, and benchmarking."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mlopt.checkpoint import save_checkpoint
from mlopt.inference import (
    InferenceConfig,
    benchmark_inference,
    compare_inference_strategies,
    load_model_from_checkpoint,
    predict,
    predict_single_samples,
    validate_prediction_consistency,
)
from mlopt.model import MLP


def _toy_model() -> MLP:
    torch.manual_seed(0)
    model = MLP(hidden_dims=[16])
    model.eval()
    return model


def _toy_data(n_samples: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(n_samples, 64, generator=generator)
    y = torch.randint(0, 10, (n_samples,), generator=generator, dtype=torch.int64)
    return x, y


def test_inference_config_validation():
    config = InferenceConfig(batch_size=32, warmup_iterations=0, measurement_iterations=1, repetitions=1)
    assert config.batch_size == 32
    assert config.to_dict()["repetitions"] == 1
    with pytest.raises(ValueError):
        InferenceConfig(batch_size=0)
    with pytest.raises(ValueError):
        InferenceConfig(warmup_iterations=-1)
    with pytest.raises(ValueError):
        InferenceConfig(measurement_iterations=0)
    with pytest.raises(ValueError):
        InferenceConfig(repetitions=0)
    with pytest.raises(ValueError):
        InferenceConfig(tolerance_atol=-1.0)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_inference_config_rejects_non_finite_tolerances(invalid_value):
    with pytest.raises(ValueError, match="tolerances"):
        InferenceConfig(tolerance_atol=invalid_value)
    with pytest.raises(ValueError, match="tolerances"):
        InferenceConfig(tolerance_rtol=invalid_value)


def test_predict_and_single_predict_are_consistent():
    model = _toy_model()
    x, _ = _toy_data(10)
    batched = predict(model, x, batch_size=4, device="cpu", use_inference_mode=True)
    batched_no_grad = predict(model, x, batch_size=4, device="cpu", use_inference_mode=False)
    single = predict_single_samples(model, x, device="cpu")
    assert batched.shape == (10, 10)
    assert torch.allclose(batched, batched_no_grad, atol=1e-5, rtol=1e-5)
    summary = validate_prediction_consistency(batched, single, atol=1e-4, rtol=1e-4)
    assert summary["allclose"] is True
    assert summary["predictions_equal"] is True
    assert summary["max_abs_diff"] < 1e-4


def test_predict_rejects_invalid_inputs():
    model = _toy_model()
    with pytest.raises(TypeError):
        predict(model, torch.randn(2, 64).double())
    with pytest.raises(TypeError):
        predict(model, [[0.0] * 64])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        predict(model, torch.randn(64))
    with pytest.raises(ValueError):
        predict(model, torch.empty(0, 64))
    bad = torch.randn(2, 64)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        predict(model, bad)
    with pytest.raises(ValueError):
        predict(model, torch.randn(2, 64), batch_size=0)


def test_benchmark_inference_records_and_consistency():
    model = _toy_model()
    x, y = _toy_data(48)
    config = InferenceConfig(
        batch_size=16, warmup_iterations=2, measurement_iterations=8, repetitions=2
    )
    records = benchmark_inference(model, x, y, config, device="cpu")
    assert [r["strategy"] for r in records] == ["single_sample", "batched", "optimized_batched"]
    for record in records:
        assert record["accuracy"] == pytest.approx(records[0]["accuracy"])
        assert 0.0 <= record["accuracy"] <= 1.0
        assert record["consistency"]["allclose"] is True
        assert record["consistency"]["predictions_equal"] is True
        assert record["p50_latency_ms"] <= record["p95_latency_ms"]
        assert record["per_sample_p50_latency_ms"] <= record["per_sample_p95_latency_ms"]
        assert record["mean_latency_ms"] > 0.0
        assert record["per_sample_mean_latency_ms"] > 0.0
        assert record["throughput_samples_per_sec"] > 0.0
        assert record["throughput_std_samples_per_sec"] >= 0.0
        assert record["latency_sample_count"] == config.measurement_iterations * config.repetitions
        assert record["total_timed_samples"] == (
            config.measurement_iterations * config.repetitions * record["batch_size"]
        )
        assert record["cpu_peak_rss_mb"] is not None
        assert record["repetitions"] == 2

    by_name = {r["strategy"]: r for r in records}
    assert by_name["single_sample"]["batch_size"] == 1
    assert by_name["single_sample"]["latency_scope"] == "per_sample"
    assert by_name["batched"]["batch_size"] == 16
    assert by_name["batched"]["latency_scope"] == "per_batch"
    for name in ("batched", "optimized_batched"):
        record = by_name[name]
        assert record["per_sample_mean_latency_ms"] == pytest.approx(
            record["mean_latency_ms"] / 16.0, rel=1e-9
        )
        assert record["per_sample_p95_latency_ms"] == pytest.approx(
            record["p95_latency_ms"] / 16.0, rel=1e-9
        )

    comparisons = compare_inference_strategies(records)
    assert comparisons["batched_vs_single_throughput_ratio"] > 0
    assert comparisons["optimized_vs_batched_throughput_ratio"] > 0


def test_benchmark_rejects_unknown_strategy():
    model = _toy_model()
    x, y = _toy_data(16)
    config = InferenceConfig(batch_size=8, warmup_iterations=0, measurement_iterations=2, repetitions=1)
    with pytest.raises(ValueError):
        benchmark_inference(model, x, y, config, strategies=("unknown",))
    with pytest.raises(ValueError):
        benchmark_inference(model, x, y, config, strategies=())
    with pytest.raises(ValueError):
        benchmark_inference(model, x[:-1], y, config)


def test_validate_prediction_consistency_detects_mismatch():
    reference = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    candidate = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    result = validate_prediction_consistency(reference, candidate)
    assert result["allclose"] is False
    assert result["predictions_equal"] is False
    assert result["max_abs_diff"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        validate_prediction_consistency(reference, torch.zeros(1, 2))


def test_load_model_from_checkpoint_restores_predictions(tmp_path: Path):
    model = _toy_model()
    x, _ = _toy_data(8)
    expected = predict(model, x, batch_size=4, device="cpu")
    path = tmp_path / "model.pt"
    save_checkpoint(path, model=model, epoch=1, config={"model": model.config()})
    loaded, payload = load_model_from_checkpoint(path, device="cpu")
    actual = predict(loaded, x, batch_size=4, device="cpu")
    assert torch.allclose(expected, actual)
    assert payload["config"]["model"]["hidden_dims"] == [16]
