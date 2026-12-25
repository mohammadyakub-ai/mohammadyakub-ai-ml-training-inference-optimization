"""Tests for metrics, benchmark result export, and result validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mlopt.benchmarking import (
    benchmark_training_config,
    generate_comparison_report,
    write_csv,
    write_json,
)
from mlopt.data import DataSplit
from mlopt.inference import InferenceConfig, benchmark_inference, compare_inference_strategies
from mlopt.metrics import (
    accuracy_score,
    aggregate_repeated_metrics,
    compute_throughput,
    get_memory_snapshot,
    latency_stats,
)
from mlopt.model import MLP
from mlopt.plotting import plot_all
from mlopt.reproducibility import get_environment_info, seed_everything


def _tiny_split(n_train: int = 32, n_val: int = 16, n_test: int = 16) -> DataSplit:
    generator = torch.Generator().manual_seed(3)
    total = n_train + n_val + n_test
    x = torch.randn(total, 64, generator=generator)
    y = torch.randint(0, 10, (total,), generator=generator, dtype=torch.int64)
    indices = np.arange(total)
    return DataSplit(
        x_train=x[:n_train],
        y_train=y[:n_train],
        x_val=x[n_train : n_train + n_val],
        y_val=y[n_train : n_train + n_val],
        x_test=x[n_train + n_val :],
        y_test=y[n_train + n_val :],
        train_indices=indices[:n_train],
        val_indices=indices[n_train : n_train + n_val],
        test_indices=indices[n_train + n_val :],
    )


def test_latency_stats_known_values():
    stats = latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["count"] == 5
    assert stats["mean_ms"] == pytest.approx(3.0)
    assert stats["std_ms"] == pytest.approx(float(np.std([1, 2, 3, 4, 5], ddof=1)))
    assert stats["min_ms"] == 1.0
    assert stats["max_ms"] == 5.0
    assert stats["p50_ms"] == pytest.approx(3.0)
    assert stats["p95_ms"] == pytest.approx(4.8)
    single = latency_stats([2.5])
    assert single["std_ms"] == 0.0
    assert single["p50_ms"] == pytest.approx(2.5)


def test_latency_stats_rejects_invalid_values():
    for invalid in ([], [1.0, float("nan")], [1.0, float("inf")], [-1.0, 2.0], [[1.0, 2.0]]):
        with pytest.raises(ValueError):
            latency_stats(invalid)


def test_compute_throughput_known_values():
    assert compute_throughput(100, 2.0) == pytest.approx(50.0)
    assert compute_throughput(0, 1.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        compute_throughput(-1, 1.0)
    with pytest.raises(ValueError):
        compute_throughput(10, 0.0)
    with pytest.raises(ValueError):
        compute_throughput(10, -2.0)
    with pytest.raises(ValueError):
        compute_throughput(10, float("nan"))
    with pytest.raises(ValueError):
        compute_throughput(True, 1.0)


def test_accuracy_score_known_and_invalid():
    predictions = torch.tensor([0, 1, 2, 3])
    targets = torch.tensor([0, 2, 2, 3])
    assert accuracy_score(predictions, targets) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        accuracy_score(torch.tensor([0, 1]), torch.tensor([0]))
    with pytest.raises(ValueError):
        accuracy_score(torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64))
    with pytest.raises(TypeError):
        accuracy_score(predictions.float(), targets)
    with pytest.raises(TypeError):
        accuracy_score("bad", targets)  # type: ignore[arg-type]


def test_aggregate_repeated_metrics():
    records = [
        {"name": "a", "batch_size": 16, "experiment": "batch_size", "repeat": 1, "metric": 1.0},
        {"name": "a", "batch_size": 16, "experiment": "batch_size", "repeat": 2, "metric": 3.0},
        {"name": "b", "batch_size": 32, "experiment": "batch_size", "repeat": 1, "metric": 5.0},
    ]
    summary = aggregate_repeated_metrics(records)
    by_name = {row["name"]: row for row in summary}
    assert by_name["a"]["repeats"] == 2
    assert by_name["a"]["metric_mean"] == pytest.approx(2.0)
    assert by_name["a"]["metric_std"] == pytest.approx(float(np.std([1.0, 3.0], ddof=1)))
    assert by_name["a"]["experiment"] == "batch_size"
    assert by_name["a"]["batch_size"] == 16
    assert by_name["b"]["repeats"] == 1
    assert by_name["b"]["metric_std"] == 0.0
    with pytest.raises(ValueError):
        aggregate_repeated_metrics([])
    with pytest.raises(ValueError):
        aggregate_repeated_metrics([{"batch_size": 16}])


def test_memory_snapshot_and_environment_info():
    snapshot = get_memory_snapshot("cpu")
    assert set(snapshot) == {
        "cpu_rss_mb",
        "cpu_peak_rss_mb",
        "gpu_allocated_memory_mb",
        "gpu_peak_memory_mb",
    }
    assert snapshot["cpu_rss_mb"] > 0.0
    assert snapshot["cpu_peak_rss_mb"] >= snapshot["cpu_rss_mb"]
    env = get_environment_info("cpu")
    for key in (
        "os",
        "python_version",
        "torch_version",
        "numpy_version",
        "scikit_learn_version",
        "cpu_model",
        "execution_device",
        "cuda_available",
    ):
        assert key in env
    assert env["execution_device"] == "cpu"


def test_seed_everything_validation_and_determinism():
    seed_everything(123)
    a = (torch.rand(3), np.random.rand(3))
    seed_everything(123)
    b = (torch.rand(3), np.random.rand(3))
    assert torch.equal(a[0], b[0])
    assert np.allclose(a[1], b[1])
    with pytest.raises(ValueError):
        seed_everything(-1)
    with pytest.raises(ValueError):
        seed_everything(True)  # type: ignore[arg-type]


def test_write_json_and_csv_roundtrip(tmp_path: Path):
    rows = [
        {"name": "a", "value": 1.5, "nested": {"x": 2}, "items": [1, 2]},
        {"name": "b", "value": 2.5, "nested": {"x": 3}, "items": [3]},
    ]
    json_path = write_json(tmp_path / "nested" / "data.json", {"rows": rows})
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["rows"][0]["name"] == "a"
    assert loaded["rows"][1]["nested"]["x"] == 3

    csv_path = write_csv(tmp_path / "data.csv", rows)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 2
    assert csv_rows[0]["name"] == "a"
    assert csv_rows[0]["nested__x"] == "2"
    assert json.loads(csv_rows[0]["items"]) == [1, 2]
    with pytest.raises(ValueError):
        write_csv(tmp_path / "empty.csv", [])


def test_training_benchmark_records_and_plot_pipeline(tmp_path: Path):
    split = _tiny_split()
    model_cfg = {"input_dim": 64, "hidden_dims": [16], "num_classes": 10, "dropout": 0.0}
    records = benchmark_training_config(
        split=split,
        model_config=model_cfg,
        training_params={
            "epochs": 1,
            "batch_size": 16,
            "learning_rate": 1e-3,
            "optimizer": "adam",
            "gradient_accumulation_steps": 1,
        },
        seed=42,
        device=torch.device("cpu"),
        repeats=2,
        experiment="batch_size",
        name="batch_size_16",
    )
    assert len(records) == 2
    record = records[0]
    assert record["experiment"] == "batch_size"
    assert record["name"] == "batch_size_16"
    assert record["training_time_s"] > 0.0
    assert record["train_only_time_s"] > 0.0
    assert record["throughput_samples_per_sec"] > 0.0
    assert 0.0 <= record["final_val_accuracy"] <= 1.0
    assert np.isfinite(record["final_train_loss"])
    assert record["cpu_peak_rss_mb"] > 0.0
    summary = aggregate_repeated_metrics(records, group_key="name")
    assert summary[0]["repeats"] == 2
    assert summary[0]["throughput_samples_per_sec_std"] >= 0.0
    with pytest.raises(ValueError):
        benchmark_training_config(
            split=split,
            model_config=model_cfg,
            training_params={"epochs": 1, "batch_size": 16},
            seed=42,
            device=torch.device("cpu"),
            repeats=0,
            experiment="batch_size",
            name="bad",
        )

    torch.manual_seed(0)
    model = MLP(hidden_dims=[16])
    inference_config = InferenceConfig(
        batch_size=16, warmup_iterations=1, measurement_iterations=4, repetitions=1
    )
    inference_records = benchmark_inference(
        model, split.x_test, split.y_test, inference_config, device="cpu"
    )
    comparisons = compare_inference_strategies(inference_records)
    environment = get_environment_info("cpu")
    reference_metrics = {
        "checkpoint": "tmp.pt",
        "test_loss": 1.0,
        "test_accuracy": 0.5,
        "test_accuracy_percent": 50.0,
    }
    report = generate_comparison_report(
        environment, summary, inference_records, comparisons, reference_metrics, {"seed": 42}
    )
    assert "Training Benchmarks" in report
    assert "batch_size_16" in report
    assert "optimized_batched" in report

    results_dir = tmp_path / "results"
    write_json(
        results_dir / "training_benchmark.json",
        {"environment": environment, "records": records, "summary": summary},
    )
    write_json(
        results_dir / "inference_benchmark.json",
        {"environment": environment, "records": inference_records, "comparisons": comparisons},
    )
    plot_paths = plot_all(results_dir)
    assert len(plot_paths) == 5
    for path in plot_paths:
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.suffix == ".png"
