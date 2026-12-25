"""Visualization of actual benchmark results stored in JSON."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.set_loglevel("WARNING")

import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON results file with clear error messages."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Required benchmark results not found: {path}. "
            "Run 'python -m mlopt.cli run-experiments --config configs/experiments.yaml' first."
        )
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save and close a figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _require_nonempty(rows: list[dict[str, Any]], description: str) -> None:
    if not rows:
        raise ValueError(f"No {description} found in benchmark results; cannot generate plot")


def plot_training_time_by_batch_size(
    training_summary: list[dict[str, Any]], output_path: Path
) -> Path:
    """Plot training time with standard deviation error bars by batch size."""
    rows = [r for r in training_summary if r.get("experiment") == "batch_size"]
    if not rows:
        rows = list(training_summary)
    rows = sorted(rows, key=lambda r: r.get("batch_size", 0))
    _require_nonempty(rows, "training summary records")
    batch_sizes = [int(r["batch_size"]) for r in rows]
    means = [float(r["training_time_s_mean"]) for r in rows]
    stds = [float(r.get("training_time_s_std", 0.0)) for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    positions = list(range(len(batch_sizes)))
    ax.bar(positions, means, yerr=stds, capsize=4, color="#4C72B0")
    for index, mean in enumerate(means):
        ax.text(index, mean, f"{mean:.3f}s", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(b) for b in batch_sizes])
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Training time (s)")
    ax.set_title("Training time by batch size (mean ± std)")
    ax.grid(axis="y", alpha=0.3)
    return _save_figure(fig, output_path)


def plot_training_throughput_comparison(
    training_summary: list[dict[str, Any]], output_path: Path
) -> Path:
    """Plot training throughput for batch-size and gradient-accumulation runs."""
    _require_nonempty(training_summary, "training summary records")
    labels = [str(r["name"]) for r in training_summary]
    means = [float(r["throughput_samples_per_sec_mean"]) for r in training_summary]
    stds = [float(r.get("throughput_samples_per_sec_std", 0.0)) for r in training_summary]
    colors = [
        "#4C72B0" if r.get("experiment") == "batch_size" else "#DD8452"
        for r in training_summary
    ]

    fig_width = max(8.0, 0.9 * len(labels) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))
    positions = list(range(len(labels)))
    ax.bar(positions, means, yerr=stds, capsize=3, color=colors)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Training throughput (samples/s)")
    ax.set_title("Training throughput comparison (mean ± std)")
    ax.grid(axis="y", alpha=0.3)
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#4C72B0", label="Batch size sweep"),
        Patch(facecolor="#DD8452", label="Gradient accumulation"),
    ]
    ax.legend(handles=legend_handles, loc="best")
    return _save_figure(fig, output_path)


def plot_inference_latency_comparison(
    inference_records: list[dict[str, Any]], output_path: Path
) -> Path:
    """Plot per-sample mean, P50, and P95 inference latency by strategy."""
    _require_nonempty(inference_records, "inference records")
    strategies = [str(r["strategy"]) for r in inference_records]
    mean_values = [float(r["per_sample_mean_latency_ms"]) for r in inference_records]
    p50_values = [float(r["per_sample_p50_latency_ms"]) for r in inference_records]
    p95_values = [float(r["per_sample_p95_latency_ms"]) for r in inference_records]

    positions = list(range(len(strategies)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([p - width for p in positions], mean_values, width, label="Mean", color="#4C72B0")
    ax.bar(positions, p50_values, width, label="P50", color="#55A868")
    ax.bar([p + width for p in positions], p95_values, width, label="P95", color="#C44E52")
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [f"{r['strategy']}\n(batch={r['batch_size']})" for r in inference_records]
    )
    ax.set_ylabel("Per-sample latency (ms)")
    ax.set_title("Inference latency comparison (model-only, per sample)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save_figure(fig, output_path)


def plot_inference_throughput_comparison(
    inference_records: list[dict[str, Any]], output_path: Path
) -> Path:
    """Plot inference throughput with standard deviation error bars."""
    _require_nonempty(inference_records, "inference records")
    labels = [
        f"{r['strategy']}\n(batch={r['batch_size']})" for r in inference_records
    ]
    means = [float(r["throughput_samples_per_sec"]) for r in inference_records]
    stds = [float(r.get("throughput_std_samples_per_sec", 0.0)) for r in inference_records]

    fig, ax = plt.subplots(figsize=(8, 5))
    positions = list(range(len(labels)))
    ax.bar(positions, means, yerr=stds, capsize=4, color="#8172B3")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title("Inference throughput comparison (mean ± std across repetitions)")
    ax.grid(axis="y", alpha=0.3)
    return _save_figure(fig, output_path)


def plot_memory_usage_comparison(
    training_summary: list[dict[str, Any]],
    inference_records: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot measured peak memory for training configurations and inference strategies."""
    _require_nonempty(training_summary, "training summary records")
    _require_nonempty(inference_records, "inference records")
    fig, (ax_train, ax_infer) = plt.subplots(1, 2, figsize=(13, 5))

    train_labels = [str(r["name"]) for r in training_summary]
    train_mem = [float(r.get("cpu_peak_rss_mb_mean", 0.0)) for r in training_summary]
    positions = list(range(len(train_labels)))
    ax_train.bar(positions, train_mem, color="#4C72B0")
    ax_train.set_xticks(positions)
    ax_train.set_xticklabels(train_labels, rotation=35, ha="right")
    ax_train.set_ylabel("CPU peak RSS (MB)")
    ax_train.set_title("Training memory (process peak RSS)")
    ax_train.grid(axis="y", alpha=0.3)

    infer_labels = [f"{r['strategy']}\n(batch={r['batch_size']})" for r in inference_records]
    infer_mem = [float(r.get("cpu_peak_rss_mb") or 0.0) for r in inference_records]
    positions = list(range(len(infer_labels)))
    ax_infer.bar(positions, infer_mem, color="#55A868")
    ax_infer.set_xticks(positions)
    ax_infer.set_xticklabels(infer_labels)
    ax_infer.set_ylabel("CPU peak RSS (MB)")
    ax_infer.set_title("Inference memory (process peak RSS)")
    ax_infer.grid(axis="y", alpha=0.3)

    gpu_values = [r.get("gpu_peak_memory_mb") for r in inference_records]
    if any(value is not None for value in gpu_values):
        ax_infer.text(
            0.02,
            0.95,
            "GPU peak memory values are recorded in inference_benchmark.json",
            transform=ax_infer.transAxes,
            fontsize=8,
            va="top",
        )

    fig.suptitle("Memory usage comparison")
    return _save_figure(fig, output_path)


def plot_all(results_dir: str | Path = "results") -> list[Path]:
    """Generate all required benchmark plots from real JSON results.

    Args:
        results_dir: Directory containing ``training_benchmark.json`` and
            ``inference_benchmark.json``.

    Returns:
        List of generated PNG paths.

    Raises:
        FileNotFoundError: If required result files are missing.
        ValueError: If result files contain no records.
    """
    directory = Path(results_dir)
    training_payload = _load_json(directory / "training_benchmark.json")
    inference_payload = _load_json(directory / "inference_benchmark.json")
    training_summary = training_payload.get("summary", [])
    inference_records = inference_payload.get("records", [])
    if not isinstance(training_summary, list) or not isinstance(inference_records, list):
        raise ValueError("Malformed benchmark JSON: expected list records")

    paths = [
        plot_training_time_by_batch_size(
            training_summary, directory / "training_time_by_batch_size.png"
        ),
        plot_training_throughput_comparison(
            training_summary, directory / "training_throughput_comparison.png"
        ),
        plot_inference_latency_comparison(
            inference_records, directory / "inference_latency_comparison.png"
        ),
        plot_inference_throughput_comparison(
            inference_records, directory / "inference_throughput_comparison.png"
        ),
        plot_memory_usage_comparison(
            training_summary, inference_records, directory / "memory_usage_comparison.png"
        ),
    ]
    for path in paths:
        logger.info("wrote plot %s", path)
    return paths
