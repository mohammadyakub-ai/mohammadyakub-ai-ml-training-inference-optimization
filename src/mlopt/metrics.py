"""Statistical and performance metric calculations."""

from __future__ import annotations

import os
import resource
from typing import Any, Sequence

import numpy as np
import torch


def _validate_latencies(latencies_ms: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate latency values and return them as a 1-D float64 NumPy array."""
    values = np.asarray(latencies_ms, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"latencies must be one-dimensional, got shape {values.shape}")
    if values.size == 0:
        raise ValueError("latencies must not be empty")
    if not np.isfinite(values).all():
        raise ValueError("latencies contain NaN or Inf values")
    if (values < 0).any():
        raise ValueError("latencies must be non-negative")
    return values


def latency_stats(latencies_ms: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Compute summary statistics for latency samples in milliseconds.

    Args:
        latencies_ms: Non-empty 1-D sequence of non-negative, finite latencies.

    Returns:
        Dictionary containing count, mean, standard deviation, min, max, P50,
        and P95 in milliseconds. Standard deviation is sample (ddof=1) for
        ``n > 1`` and 0.0 for a single sample.

    Raises:
        ValueError: If input is empty, non-1-D, non-finite, or negative.
    """
    values = _validate_latencies(latencies_ms)
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return {
        "count": int(values.size),
        "mean_ms": float(np.mean(values)),
        "std_ms": std,
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def compute_throughput(num_samples: int, elapsed_seconds: float) -> float:
    """Compute throughput in samples per second.

    Args:
        num_samples: Number of processed samples (non-negative integer).
        elapsed_seconds: Elapsed wall-clock time in seconds (positive).

    Returns:
        Throughput in samples/second.

    Raises:
        ValueError: If inputs are invalid or elapsed time is non-positive.
    """
    if not isinstance(num_samples, (int, np.integer)) or isinstance(num_samples, bool) or num_samples < 0:
        raise ValueError(f"num_samples must be a non-negative integer, got {num_samples!r}")
    if not isinstance(elapsed_seconds, (int, float, np.floating)) or isinstance(elapsed_seconds, bool):
        raise ValueError(f"elapsed_seconds must be a number, got {type(elapsed_seconds).__name__}")
    elapsed = float(elapsed_seconds)
    if not np.isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError(f"elapsed_seconds must be finite and positive, got {elapsed}")
    return float(num_samples) / elapsed


def accuracy_score(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute classification accuracy in the range [0, 1].

    Args:
        predictions: Predicted class indices, shape ``(N,)``.
        targets: Ground-truth class indices, shape ``(N,)``.

    Returns:
        Fraction of correctly predicted samples.

    Raises:
        TypeError: If inputs are not integer tensors.
        ValueError: If shapes mismatch, tensors are empty, or labels are negative.
    """
    if not isinstance(predictions, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("predictions and targets must be torch.Tensor instances")
    if predictions.is_floating_point() or targets.is_floating_point():
        raise TypeError("predictions and targets must be integer tensors")
    if predictions.ndim != 1 or targets.ndim != 1:
        raise ValueError("predictions and targets must be 1-D tensors")
    if predictions.shape != targets.shape:
        raise ValueError(f"Shape mismatch: predictions {tuple(predictions.shape)} vs targets {tuple(targets.shape)}")
    if predictions.numel() == 0:
        raise ValueError("predictions and targets must not be empty")
    return float((predictions == targets).to(torch.float64).mean().item())


def _read_proc_status_mb() -> tuple[float | None, float | None]:
    """Read current and peak resident set size in MiB from /proc/self/status."""
    status_path = "/proc/self/status"
    current_kb: int | None = None
    peak_kb: int | None = None
    try:
        with open(status_path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    current_kb = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    peak_kb = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None, None
    return (
        current_kb / 1024.0 if current_kb is not None else None,
        peak_kb / 1024.0 if peak_kb is not None else None,
    )


def get_memory_snapshot(
    device: str | torch.device | None = None,
    reset_gpu_peak: bool = False,
) -> dict[str, float | None]:
    """Collect CPU and, when available, CUDA memory measurements.

    CPU values come from ``/proc/self/status`` (VmRSS/VmHWM) with a
    ``resource.getrusage`` fallback. Note that ``cpu_peak_rss_mb`` is the
    process-lifetime high-water mark, not an isolated per-experiment measurement.
    GPU values report allocated and peak allocated device memory when CUDA is
    active.

    Args:
        device: Execution device; GPU statistics are only collected for CUDA.
        reset_gpu_peak: If True, reset CUDA peak memory statistics before
            reporting (useful at the start of a new experiment).

    Returns:
        Dictionary with ``cpu_rss_mb``, ``cpu_peak_rss_mb``,
        ``gpu_allocated_memory_mb``, and ``gpu_peak_memory_mb`` (``None`` when
        CUDA/device is unavailable).
    """
    if reset_gpu_peak and torch.cuda.is_available() and device is not None:
        resolved = torch.device(device) if not isinstance(device, torch.device) else device
        if resolved.type == "cuda":
            torch.cuda.synchronize(resolved)
            torch.cuda.reset_peak_memory_stats(resolved)

    current_mb, peak_mb = _read_proc_status_mb()
    if peak_mb is None:
        # ru_maxrss is in KiB on Linux and bytes on macOS.
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 1024.0 * 1024.0 if os.uname().sysname == "Darwin" else 1024.0
        peak_mb = maxrss / divisor
    if current_mb is None:
        current_mb = peak_mb

    gpu_allocated: float | None = None
    gpu_peak: float | None = None
    if torch.cuda.is_available() and device is not None:
        resolved = torch.device(device) if not isinstance(device, torch.device) else device
        if resolved.type == "cuda":
            gpu_allocated = float(torch.cuda.memory_allocated(resolved) / (1024.0 * 1024.0))
            gpu_peak = float(torch.cuda.max_memory_allocated(resolved) / (1024.0 * 1024.0))

    return {
        "cpu_rss_mb": float(current_mb),
        "cpu_peak_rss_mb": float(peak_mb),
        "gpu_allocated_memory_mb": gpu_allocated,
        "gpu_peak_memory_mb": gpu_peak,
    }


def aggregate_repeated_metrics(records: list[dict[str, Any]], group_key: str = "name") -> list[dict[str, Any]]:
    """Aggregate numeric metrics across repeated runs grouped by ``group_key``.

    Args:
        records: Raw benchmark record dictionaries.
        group_key: Field used to group repeated runs.

    Returns:
        List of aggregated records containing group metadata, repeat counts, and
        ``<metric>_mean``/``<metric>_std`` entries for numeric metrics.

    Raises:
        ValueError: If ``records`` is empty or lacks ``group_key``.
    """
    if not records:
        raise ValueError("records must not be empty")

    groups: dict[Any, list[dict[str, Any]]] = {}
    for record in records:
        if group_key not in record:
            raise ValueError(f"Record is missing grouping key {group_key!r}")
        groups.setdefault(record[group_key], []).append(record)

    aggregated: list[dict[str, Any]] = []
    for key, group in groups.items():
        first = dict(group[0])
        numeric_keys = []
        for field, value in first.items():
            if field in (group_key, "repeat"):
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and all(
                isinstance(item.get(field), (int, float)) and not isinstance(item.get(field), bool) for item in group
            ):
                numeric_keys.append(field)

        summary: dict[str, Any] = {
            group_key: key,
            "repeats": len(group),
        }
        for meta_field in (
            "experiment",
            "batch_size",
            "gradient_accumulation_steps",
            "effective_batch_size",
            "strategy",
        ):
            if meta_field in first and meta_field not in summary:
                summary[meta_field] = first[meta_field]

        for field in numeric_keys:
            values = np.asarray([float(item[field]) for item in group], dtype=np.float64)
            summary[f"{field}_mean"] = float(np.mean(values))
            summary[f"{field}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        aggregated.append(summary)
    return aggregated
