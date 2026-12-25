"""Inference strategies, prediction utilities, and inference benchmarking."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from mlopt.checkpoint import CheckpointError, load_checkpoint
from mlopt.metrics import compute_throughput, get_memory_snapshot, latency_stats
from mlopt.model import build_model
from mlopt.reproducibility import resolve_device

logger = logging.getLogger(__name__)

STRATEGY_DESCRIPTIONS = {
    "single_sample": "Single-sample forward passes with torch.no_grad() (Strategy A baseline).",
    "batched": "Batched forward passes with torch.no_grad() (Strategy B baseline).",
    "optimized_batched": "Batched forward passes with torch.inference_mode() (Strategy C optimized).",
}


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for inference benchmarking.

    ``measurement_iterations`` counts timed forward calls (single samples for
    the single-sample strategy, batches for batched strategies). Each strategy
    is repeated ``repetitions`` times; all per-step latencies are aggregated.
    """

    batch_size: int = 64
    warmup_iterations: int = 20
    measurement_iterations: int = 200
    repetitions: int = 5
    tolerance_atol: float = 1e-4
    tolerance_rtol: float = 1e-4

    def __post_init__(self) -> None:
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size!r}")
        if (
            not isinstance(self.warmup_iterations, int)
            or isinstance(self.warmup_iterations, bool)
            or self.warmup_iterations < 0
        ):
            raise ValueError(
                f"warmup_iterations must be a non-negative integer, got {self.warmup_iterations!r}"
            )
        if (
            not isinstance(self.measurement_iterations, int)
            or isinstance(self.measurement_iterations, bool)
            or self.measurement_iterations < 1
        ):
            raise ValueError(
                "measurement_iterations must be a positive integer, "
                f"got {self.measurement_iterations!r}"
            )
        if not isinstance(self.repetitions, int) or isinstance(self.repetitions, bool) or self.repetitions < 1:
            raise ValueError(f"repetitions must be a positive integer, got {self.repetitions!r}")
        if (
            not math.isfinite(self.tolerance_atol)
            or not math.isfinite(self.tolerance_rtol)
            or self.tolerance_atol < 0
            or self.tolerance_rtol < 0
        ):
            raise ValueError("Prediction tolerances must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of the configuration."""
        return asdict(self)

    @classmethod
    def from_dict(cls, config: dict[str, Any] | None) -> "InferenceConfig":
        """Build an :class:`InferenceConfig` from a configuration dictionary."""
        cfg = config or {}
        if not isinstance(cfg, dict):
            raise ValueError(f"inference config must be a dictionary, got {type(cfg).__name__}")
        return cls(
            batch_size=int(cfg.get("batch_size", 64)),
            warmup_iterations=int(cfg.get("warmup_iterations", 20)),
            measurement_iterations=int(cfg.get("measurement_iterations", 200)),
            repetitions=int(cfg.get("repetitions", 5)),
            tolerance_atol=float(cfg.get("tolerance_atol", 1e-4)),
            tolerance_rtol=float(cfg.get("tolerance_rtol", 1e-4)),
        )


def _synchronize(device: torch.device) -> None:
    """Synchronize CUDA when running on a CUDA device."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _no_grad_context():
    """Return a torch.no_grad() context manager."""
    return torch.no_grad()


def _inference_mode_context():
    """Return a torch.inference_mode() context manager."""
    return torch.inference_mode()


def _strategy_context(use_inference_mode: bool):
    """Return the appropriate autograd-disabled context manager."""
    return _inference_mode_context() if use_inference_mode else _no_grad_context()


def predict(
    model: nn.Module,
    x: torch.Tensor,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    use_inference_mode: bool = True,
) -> torch.Tensor:
    """Predict logits for a feature tensor without gradient tracking.

    Args:
        model: Model in evaluation mode (set here defensively).
        x: Float32 feature tensor of shape ``(N, input_dim)``.
        batch_size: Positive batch size used for batched forward passes.
        device: Target device.
        use_inference_mode: If True use ``torch.inference_mode()``, otherwise
            ``torch.no_grad()``.

    Returns:
        Logits tensor on CPU of shape ``(N, num_classes)``.

    Raises:
        TypeError: If ``x`` is not a float32 tensor.
        ValueError: If ``x`` is malformed, empty, has non-finite values, or
            ``batch_size`` is invalid.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype != torch.float32:
        raise TypeError(f"x must be float32, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D of shape (N, input_dim), got {tuple(x.shape)}")
    if x.shape[0] == 0:
        raise ValueError("x must contain at least one sample")
    if not torch.isfinite(x).all():
        raise ValueError("x contains NaN or Inf values")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    resolved = resolve_device(device)
    model.eval()
    model.to(resolved)
    outputs: list[torch.Tensor] = []
    with _strategy_context(use_inference_mode):
        for start in range(0, x.shape[0], batch_size):
            batch = x[start : start + batch_size].to(resolved)
            logits = model(batch)
            outputs.append(logits.detach().to("cpu"))
    return torch.cat(outputs, dim=0)


def predict_single_samples(
    model: nn.Module,
    x: torch.Tensor,
    device: str | torch.device = "cpu",
    use_inference_mode: bool = False,
) -> torch.Tensor:
    """Predict logits one sample at a time and return them on CPU."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.float32:
        raise TypeError("x must be a 2-D float32 tensor")
    if x.shape[0] == 0:
        raise ValueError("x must contain at least one sample")
    resolved = resolve_device(device)
    model.eval()
    model.to(resolved)
    outputs: list[torch.Tensor] = []
    with _strategy_context(use_inference_mode):
        for index in range(x.shape[0]):
            sample = x[index : index + 1].to(resolved)
            outputs.append(model(sample).detach().to("cpu"))
    return torch.cat(outputs, dim=0)


def load_model_from_checkpoint(
    path: str | Path,
    model_config: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Build a model, restore weights from a checkpoint, and set eval mode.

    Args:
        path: Checkpoint path.
        model_config: Optional model configuration. If omitted, uses
            ``payload["config"]["model"]`` when present, else MLP defaults.
        device: Device to map checkpoint tensors onto.

    Returns:
        Tuple of ``(model, checkpoint_payload)``.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        CheckpointError: If restoration fails.
    """
    resolved = resolve_device(device)
    payload = load_checkpoint(path, map_location=resolved)
    config = model_config
    if config is None:
        saved = payload.get("config", {})
        if isinstance(saved, dict) and isinstance(saved.get("model"), dict):
            config = saved["model"]
    model = build_model(config)
    try:
        model.load_state_dict(payload["model_state_dict"])
    except (RuntimeError, ValueError) as exc:
        raise CheckpointError(f"Model state dict does not match checkpoint: {exc}") from exc
    model.to(resolved)
    model.eval()
    return model, payload


def validate_prediction_consistency(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Compare two logits tensors and summarize prediction agreement.

    Returns:
        Dictionary with ``allclose``, ``predictions_equal``, and
        ``max_abs_diff``.
    """
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: {tuple(reference_logits.shape)} vs {tuple(candidate_logits.shape)}"
        )
    diff = (reference_logits - candidate_logits).abs()
    max_abs_diff = float(diff.max().item()) if diff.numel() else 0.0
    return {
        "allclose": bool(torch.allclose(reference_logits, candidate_logits, atol=atol, rtol=rtol)),
        "predictions_equal": bool(
            torch.equal(reference_logits.argmax(dim=1), candidate_logits.argmax(dim=1))
        ),
        "max_abs_diff": max_abs_diff,
    }


def _build_cycle_batches(
    x: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Pre-build one full cycle of fixed-size batches wrapping the test tensor.

    The starting offset advances by ``batch_size`` modulo ``N``. The sequence
    repeats after ``N / gcd(N, batch_size)`` steps, so only the unique cycle is
    materialized. This keeps input creation and host-to-device transfer outside
    the timed region (model-only latency) without allocating one tensor per
    timed call.
    """
    n_samples = x.shape[0]
    cycle_length = n_samples // math.gcd(n_samples, batch_size)
    offsets = torch.arange(batch_size)
    batches: list[torch.Tensor] = []
    for step in range(cycle_length):
        start = (step * batch_size) % n_samples
        indices = (start + offsets) % n_samples
        batches.append(x.index_select(0, indices).to(device))
    return batches


def _compute_full_predictions(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    device: torch.device,
    strategy: str,
) -> dict[str, Any]:
    """Compute full test predictions and accuracy for one strategy."""
    if strategy == "single_sample":
        logits = predict_single_samples(model, x, device=device, use_inference_mode=False)
    elif strategy == "batched":
        logits = predict(model, x, batch_size=batch_size, device=device, use_inference_mode=False)
    elif strategy == "optimized_batched":
        logits = predict(model, x, batch_size=batch_size, device=device, use_inference_mode=True)
    else:  # pragma: no cover - internal guard
        raise ValueError(f"Unknown inference strategy: {strategy!r}")
    predictions = logits.argmax(dim=1)
    accuracy = float((predictions == y.to(torch.int64)).to(torch.float64).mean().item())
    return {"logits": logits, "predictions": predictions, "accuracy": accuracy}


def benchmark_inference(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    config: InferenceConfig,
    device: str | torch.device = "cpu",
    strategies: tuple[str, ...] = ("single_sample", "batched", "optimized_batched"),
) -> list[dict[str, Any]]:
    """Benchmark inference strategies with warm-up, timing, and validation.

    Model-only latency is measured: inputs are pre-materialized on the target
    device and only the forward pass is timed. For batched strategies the
    reported ``mean_latency_ms``/``p50_latency_ms``/``p95_latency_ms`` are
    per-batch latencies; per-sample values are also reported by dividing by
    the effective batch size. The single-sample strategy reports per-sample
    latencies directly.

    Args:
        model: Trained model.
        x_test: Float32 test features of shape ``(N, input_dim)``.
        y_test: Int64 test labels of shape ``(N,)``.
        config: Inference benchmark configuration.
        device: Execution device.
        strategies: Strategy names to benchmark.

    Returns:
        List of result dictionaries, one per strategy.

    Raises:
        ValueError: If inputs or strategy names are invalid.
        RuntimeError: If prediction consistency validation fails.
    """
    if not isinstance(x_test, torch.Tensor) or x_test.dtype != torch.float32 or x_test.ndim != 2:
        raise ValueError("x_test must be a 2-D float32 tensor")
    if not isinstance(y_test, torch.Tensor) or y_test.dtype != torch.int64 or y_test.ndim != 1:
        raise ValueError("y_test must be a 1-D int64 tensor")
    if x_test.shape[0] == 0 or x_test.shape[0] != y_test.shape[0]:
        raise ValueError("x_test and y_test must be non-empty and have matching lengths")
    if not torch.isfinite(x_test).all():
        raise ValueError("x_test contains NaN or Inf values")
    unknown = [s for s in strategies if s not in STRATEGY_DESCRIPTIONS]
    if unknown:
        raise ValueError(f"Unknown inference strategies: {unknown}")
    if not strategies:
        raise ValueError("strategies must not be empty")

    resolved = resolve_device(device)
    model.eval()
    model.to(resolved)
    x_cpu = x_test.to("cpu")
    y_cpu = y_test.to("cpu")

    full_reference: dict[str, dict[str, Any]] = {}
    for name in strategies:
        full_reference[name] = _compute_full_predictions(
            model, x_cpu, y_cpu, config.batch_size, resolved, name
        )

    baseline_name = "batched" if "batched" in strategies else strategies[0]
    baseline_logits = full_reference[baseline_name]["logits"]

    results: list[dict[str, Any]] = []
    for strategy in strategies:
        effective_batch_size = 1 if strategy == "single_sample" else config.batch_size
        use_inference_mode = strategy == "optimized_batched"

        full = full_reference[strategy]
        consistency = validate_prediction_consistency(
            baseline_logits,
            full["logits"],
            atol=config.tolerance_atol,
            rtol=config.tolerance_rtol,
        )
        if not consistency["allclose"]:
            raise RuntimeError(
                f"Prediction consistency failed for strategy {strategy!r}: {consistency}"
            )

        cycle_batches = _build_cycle_batches(x_cpu, effective_batch_size, resolved)
        cycle_len = len(cycle_batches)
        warmup_batches = [
            cycle_batches[index % cycle_len] for index in range(config.warmup_iterations)
        ]
        measured_batches = [
            cycle_batches[(config.warmup_iterations + index) % cycle_len]
            for index in range(config.measurement_iterations)
        ]

        memory_before = get_memory_snapshot(resolved, reset_gpu_peak=True)
        all_latencies_ms: list[float] = []
        repetition_throughputs: list[float] = []
        samples_per_rep = effective_batch_size * config.measurement_iterations

        with _strategy_context(use_inference_mode):
            for warmup_batch in warmup_batches:
                model(warmup_batch)
            _synchronize(resolved)

            for _rep in range(config.repetitions):
                latencies_ms: list[float] = []
                for batch in measured_batches:
                    _synchronize(resolved)
                    start = time.perf_counter()
                    logits = model(batch)
                    _synchronize(resolved)
                    elapsed = time.perf_counter() - start
                    del logits
                    latencies_ms.append(elapsed * 1000.0)
                rep_elapsed_s = sum(latencies_ms) / 1000.0
                repetition_throughputs.append(compute_throughput(samples_per_rep, rep_elapsed_s))
                all_latencies_ms.extend(latencies_ms)

        memory_after = get_memory_snapshot(resolved, reset_gpu_peak=False)
        latency_summary = latency_stats(all_latencies_ms)
        per_sample_latencies = [value / effective_batch_size for value in all_latencies_ms]
        per_sample_summary = latency_stats(per_sample_latencies)

        throughput_values = torch.tensor(repetition_throughputs, dtype=torch.float64)
        throughput_mean = float(throughput_values.mean().item())
        throughput_std = (
            float(throughput_values.std(unbiased=True).item())
            if throughput_values.numel() > 1
            else 0.0
        )

        record: dict[str, Any] = {
            "strategy": strategy,
            "description": STRATEGY_DESCRIPTIONS[strategy],
            "device": str(resolved),
            "batch_size": effective_batch_size,
            "warmup_iterations": config.warmup_iterations,
            "measurement_iterations": config.measurement_iterations,
            "repetitions": config.repetitions,
            "samples_per_repetition": samples_per_rep,
            "total_timed_samples": samples_per_rep * config.repetitions,
            "latency_scope": "per_sample" if effective_batch_size == 1 else "per_batch",
            "mean_latency_ms": latency_summary["mean_ms"],
            "std_latency_ms": latency_summary["std_ms"],
            "p50_latency_ms": latency_summary["p50_ms"],
            "p95_latency_ms": latency_summary["p95_ms"],
            "min_latency_ms": latency_summary["min_ms"],
            "max_latency_ms": latency_summary["max_ms"],
            "latency_sample_count": latency_summary["count"],
            "per_sample_mean_latency_ms": per_sample_summary["mean_ms"],
            "per_sample_std_latency_ms": per_sample_summary["std_ms"],
            "per_sample_p50_latency_ms": per_sample_summary["p50_ms"],
            "per_sample_p95_latency_ms": per_sample_summary["p95_ms"],
            "throughput_samples_per_sec": throughput_mean,
            "throughput_std_samples_per_sec": throughput_std,
            "repetition_throughputs_samples_per_sec": repetition_throughputs,
            "accuracy": full["accuracy"],
            "consistency": {
                "reference_strategy": baseline_name,
                **consistency,
            },
            "memory_before_mb": memory_before,
            "memory_after_mb": memory_after,
            "cpu_peak_rss_mb": memory_after["cpu_peak_rss_mb"],
            "gpu_peak_memory_mb": memory_after["gpu_peak_memory_mb"],
        }
        logger.info(
            "strategy=%s batch=%d throughput=%.1f samples/s mean=%.4f ms p95=%.4f ms accuracy=%.4f",
            strategy,
            effective_batch_size,
            throughput_mean,
            per_sample_summary["mean_ms"],
            per_sample_summary["p95_ms"],
            full["accuracy"],
        )
        results.append(record)

    return results


def compare_inference_strategies(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute relative speedups between baseline and optimized strategies.

    Args:
        records: Inference benchmark records.

    Returns:
        Dictionary of derived comparisons that are only included when relevant
        strategies are present.
    """
    by_name = {record["strategy"]: record for record in records}
    comparisons: dict[str, Any] = {}
    if "batched" in by_name and "single_sample" in by_name:
        batched = by_name["batched"]
        single = by_name["single_sample"]
        comparisons["batched_vs_single_throughput_ratio"] = (
            batched["throughput_samples_per_sec"] / single["throughput_samples_per_sec"]
        )
    if "batched" in by_name and "optimized_batched" in by_name:
        batched = by_name["batched"]
        optimized = by_name["optimized_batched"]
        comparisons["optimized_vs_batched_throughput_ratio"] = (
            optimized["throughput_samples_per_sec"] / batched["throughput_samples_per_sec"]
        )
        comparisons["optimized_vs_batched_p95_latency_ratio"] = (
            optimized["per_sample_p95_latency_ms"] / batched["per_sample_p95_latency_ms"]
        )
    return comparisons
