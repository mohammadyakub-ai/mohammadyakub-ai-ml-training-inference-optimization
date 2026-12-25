"""Benchmarking framework, result storage, and comparison reports."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable

import torch
import yaml

from mlopt.data import DataSplit, data_config_from_dict, load_digits_split, make_dataloaders
from mlopt.inference import (
    InferenceConfig,
    benchmark_inference,
    compare_inference_strategies,
    load_model_from_checkpoint,
    predict,
)
from mlopt.metrics import (
    aggregate_repeated_metrics,
    compute_throughput,
    get_memory_snapshot,
)
from mlopt.model import build_model
from mlopt.reproducibility import get_environment_info, resolve_device, seed_everything
from mlopt.training import TrainingConfig, create_optimizer, evaluate, fit

logger = logging.getLogger(__name__)

DEFAULT_TRAINING_FIELDS: dict[str, Any] = {
    "epochs": 20,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "optimizer": "adam",
    "gradient_accumulation_steps": 1,
}


def _to_builtin(value: Any) -> Any:
    """Recursively convert NumPy/PyTorch scalars and containers to JSON-safe types."""
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, RuntimeError):
            pass
    return value


def write_json(path: str | Path, payload: Any) -> Path:
    """Write JSON with stable formatting, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(_to_builtin(payload), handle, indent=2, sort_keys=False)
        handle.write("\n")
    return target


def _flatten_record(record: dict[str, Any], parent: str = "", sep: str = "__") -> dict[str, Any]:
    """Flatten nested dictionaries/lists for CSV export."""
    flat: dict[str, Any] = {}
    for key, value in record.items():
        full_key = f"{parent}{sep}{key}" if parent else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_record(value, parent=full_key, sep=sep))
        elif isinstance(value, (list, tuple)):
            flat[full_key] = json.dumps(_to_builtin(value))
        elif value is None:
            flat[full_key] = ""
        else:
            flat[full_key] = _to_builtin(value)
    return flat


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    """Write a list of dictionaries to CSV, flattening nested structures.

    Raises:
        ValueError: If ``rows`` is empty.
    """
    row_list = [dict(row) for row in rows]
    if not row_list:
        raise ValueError("Cannot write CSV from an empty row list")
    flat_rows = [_flatten_record(row) for row in row_list]
    fieldnames: list[str] = []
    for row in flat_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)
    return target


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        path: Path to a YAML file.

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If YAML is malformed or does not define a mapping.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Config file {config_path} must contain a mapping at the top level")
    return data


def _configure_runtime(config: dict[str, Any]) -> tuple[torch.device, bool, int | None]:
    """Resolve device, determinism flag, and thread count from config."""
    device = resolve_device(str(config.get("device", "auto")))
    deterministic = bool(config.get("deterministic", True))
    num_threads = config.get("num_threads")
    if num_threads is not None:
        if not isinstance(num_threads, int) or isinstance(num_threads, bool) or num_threads < 1:
            raise ValueError(f"num_threads must be a positive integer or null, got {num_threads!r}")
        torch.set_num_threads(num_threads)
    return device, deterministic, num_threads


def _prepare_split(config: dict[str, Any], seed: int) -> DataSplit:
    """Load the dataset split according to configuration."""
    data_cfg = data_config_from_dict(config)
    return load_digits_split(
        seed=seed,
        test_size=data_cfg["test_size"],
        val_size=data_cfg["val_size"],
        normalize=data_cfg["normalize"],
    )


def benchmark_training_config(
    split: DataSplit,
    model_config: dict[str, Any],
    training_params: dict[str, Any],
    seed: int,
    device: torch.device,
    repeats: int,
    experiment: str,
    name: str,
    deterministic: bool = True,
    num_workers: int = 0,
) -> list[dict[str, Any]]:
    """Benchmark one training configuration with repeated measurements.

    Args:
        split: Deterministic data split.
        model_config: Model configuration dictionary.
        training_params: Training configuration values.
        seed: Random seed.
        device: Resolved execution device.
        repeats: Number of repeated runs.
        experiment: Experiment category name (e.g. ``"batch_size"``).
        name: Unique configuration name.
        deterministic: Whether to request deterministic algorithms.
        num_workers: DataLoader worker count.

    Returns:
        List of raw measurement records (one per repeat).

    Raises:
        ValueError: If ``repeats`` is not positive.
    """
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}")
    params = {**DEFAULT_TRAINING_FIELDS, **training_params}
    config = TrainingConfig.from_dict(params, default_device=str(device), default_seed=seed)
    config = TrainingConfig(
        epochs=config.epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        optimizer=config.optimizer,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        seed=seed,
        device=str(device),
    )
    records: list[dict[str, Any]] = []
    for repeat in range(1, repeats + 1):
        seed_everything(seed, deterministic=deterministic)
        train_loader, val_loader, _ = make_dataloaders(
            split,
            batch_size=config.batch_size,
            train_shuffle=True,
            seed=seed,
            num_workers=num_workers,
        )
        model = build_model(model_config).to(device)
        model_parameters = model.count_parameters()
        optimizer = create_optimizer(model, config)
        memory_before = get_memory_snapshot(device, reset_gpu_peak=True)

        fit_start = time.perf_counter()
        history = fit(
            model,
            train_loader,
            val_loader,
            config,
            device=device,
            optimizer=optimizer,
            checkpoint_path=None,
        )
        total_time = time.perf_counter() - fit_start
        memory_after = get_memory_snapshot(device, reset_gpu_peak=False)

        train_only_time = float(sum(history["train_duration_s"]))
        validation_time = float(sum(history.get("val_duration_s", [])))
        samples_per_epoch = int(split.x_train.shape[0])
        total_train_samples = samples_per_epoch * config.epochs
        throughput = compute_throughput(total_train_samples, train_only_time)
        cpu_peak = memory_after["cpu_peak_rss_mb"]
        cpu_before = memory_before["cpu_rss_mb"]
        record: dict[str, Any] = {
            "experiment": experiment,
            "name": name,
            "repeat": repeat,
            "batch_size": config.batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "effective_batch_size": config.effective_batch_size,
            "epochs": config.epochs,
            "seed": seed,
            "device": str(device),
            "optimizer": config.optimizer,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "samples_per_epoch": samples_per_epoch,
            "total_training_samples": total_train_samples,
            "training_time_s": total_time,
            "train_only_time_s": train_only_time,
            "validation_time_s": validation_time,
            "throughput_samples_per_sec": throughput,
            "final_train_loss": float(history["train_loss"][-1]),
            "final_train_accuracy": float(history["train_accuracy"][-1]),
            "final_val_loss": float(history["val_loss"][-1]) if history["val_loss"] else None,
            "final_val_accuracy": float(history["val_accuracy"][-1]) if history["val_accuracy"] else None,
            "validation_accuracy_percent": (
                float(history["val_accuracy"][-1]) * 100.0 if history["val_accuracy"] else None
            ),
            "num_parameters": model_parameters,
            "cpu_peak_rss_mb": cpu_peak,
            "cpu_rss_delta_mb": max(0.0, float(cpu_peak) - float(cpu_before)),
            "gpu_peak_memory_mb": memory_after["gpu_peak_memory_mb"],
            "gpu_allocated_memory_mb": memory_after["gpu_allocated_memory_mb"],
        }
        logger.info(
            "training experiment=%s name=%s repeat=%d time=%.4fs throughput=%.1f samples/s val_acc=%.4f",
            experiment,
            name,
            repeat,
            total_time,
            throughput,
            history["val_accuracy"][-1] if history["val_accuracy"] else float("nan"),
        )
        records.append(record)
    return records


def _training_params_from_config(training_cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Extract training parameters from a config section."""
    params = {**DEFAULT_TRAINING_FIELDS, **(training_cfg or {})}
    params["seed"] = seed
    return params


def run_batch_size_experiments(
    split: DataSplit,
    config: dict[str, Any],
    device: torch.device,
    deterministic: bool = True,
) -> list[dict[str, Any]]:
    """Run training experiments across configured batch sizes."""
    seed = int(config.get("seed", 42))
    model_cfg = config.get("model", {}) or {}
    training_cfg = config.get("training", {}) or {}
    num_workers = int((config.get("data", {}) or {}).get("num_workers", 0))
    repeats = int(training_cfg.get("repeats", 1))
    batch_sizes = config.get("batch_sizes", [16, 32, 64, 128])
    if not isinstance(batch_sizes, list) or not batch_sizes:
        raise ValueError("batch_sizes must be a non-empty list")
    base_params = _training_params_from_config(training_cfg, seed)
    records: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"Invalid batch size: {batch_size!r}")
        params = {
            **base_params,
            "batch_size": batch_size,
            "gradient_accumulation_steps": 1,
        }
        records.extend(
            benchmark_training_config(
                split=split,
                model_config=model_cfg,
                training_params=params,
                seed=seed,
                device=device,
                repeats=repeats,
                experiment="batch_size",
                name=f"batch_size_{batch_size}",
                deterministic=deterministic,
                num_workers=num_workers,
            )
        )
    return records


def run_gradient_accumulation_experiments(
    split: DataSplit,
    config: dict[str, Any],
    device: torch.device,
    deterministic: bool = True,
) -> list[dict[str, Any]]:
    """Run configured gradient accumulation / effective batch-size experiments."""
    seed = int(config.get("seed", 42))
    model_cfg = config.get("model", {}) or {}
    training_cfg = config.get("training", {}) or {}
    num_workers = int((config.get("data", {}) or {}).get("num_workers", 0))
    repeats = int(training_cfg.get("repeats", 1))
    experiments = config.get("gradient_accumulation_experiments", [])
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("gradient_accumulation_experiments must be a non-empty list")
    base_params = _training_params_from_config(training_cfg, seed)
    records: list[dict[str, Any]] = []
    for item in experiments:
        if not isinstance(item, dict):
            raise ValueError(f"Each gradient accumulation experiment must be a dict, got {item!r}")
        name = str(item.get("name", "unnamed"))
        params = {
            **base_params,
            "batch_size": int(item["batch_size"]),
            "gradient_accumulation_steps": int(item.get("gradient_accumulation_steps", 1)),
        }
        records.extend(
            benchmark_training_config(
                split=split,
                model_config=model_cfg,
                training_params=params,
                seed=seed,
                device=device,
                repeats=int(item.get("repeats", repeats)),
                experiment="gradient_accumulation",
                name=name,
                deterministic=deterministic,
                num_workers=num_workers,
            )
        )
    return records


def _train_reference_model(
    split: DataSplit,
    config: dict[str, Any],
    device: torch.device,
    deterministic: bool,
    checkpoint_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train a reference model, save a checkpoint, and evaluate on the test split."""
    seed = int(config.get("seed", 42))
    model_cfg = config.get("model", {}) or {}
    ref_cfg = config.get("reference_training", config.get("training", {})) or {}
    params = _training_params_from_config(ref_cfg, seed)
    training_config = TrainingConfig.from_dict(params, default_device=str(device), default_seed=seed)
    training_config = TrainingConfig(
        epochs=training_config.epochs,
        batch_size=training_config.batch_size,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        optimizer=training_config.optimizer,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        seed=seed,
        device=str(device),
    )
    num_workers = int((config.get("data", {}) or {}).get("num_workers", 0))

    seed_everything(seed, deterministic=deterministic)
    train_loader, val_loader, test_loader = make_dataloaders(
        split,
        batch_size=training_config.batch_size,
        train_shuffle=True,
        seed=seed,
        num_workers=num_workers,
    )
    model = build_model(model_cfg).to(device)
    checkpoint_config = {
        "model": model_cfg,
        "training": training_config.to_dict(),
        "seed": seed,
        "experiment": "reference_inference_model",
    }
    history = fit(
        model,
        train_loader,
        val_loader,
        training_config,
        device=device,
        checkpoint_path=str(checkpoint_path),
        checkpoint_config=checkpoint_config,
    )
    criterion = torch.nn.CrossEntropyLoss()
    test_metrics = evaluate(model, test_loader, criterion, device)
    train_metrics = {
        "training_config": training_config.to_dict(),
        "epochs_completed": len(history["epochs"]),
        "checkpoint": str(checkpoint_path),
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_accuracy_percent": test_metrics["accuracy"] * 100.0,
        "history": history,
    }
    return train_metrics, {"model": model, "history": history, "test_metrics": test_metrics}


def _save_inference_outputs(
    results_dir: str | Path,
    environment: dict[str, Any],
    inference_config: InferenceConfig,
    records: list[dict[str, Any]],
    comparisons: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save inference benchmark results to JSON/CSV and return the payload."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "environment": environment,
        "config": inference_config.to_dict(),
        "records": records,
        "comparisons": comparisons,
        **(extra or {}),
    }
    write_json(out_dir / "inference_benchmark.json", payload)
    write_csv(out_dir / "inference_benchmark.csv", records)
    return payload


def run_training_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    """Execute the ``train`` workflow from configuration.

    Trains the configured model on the train split, validates each epoch, saves
    a complete checkpoint, and evaluates on the held-out test split.

    Returns:
        Dictionary containing environment, history, test metrics, and checkpoint path.
    """
    seed = int(config.get("seed", 42))
    device, deterministic, num_threads = _configure_runtime(config)
    split = _prepare_split(config, seed)
    model_cfg = config.get("model", {}) or {}
    training_cfg = config.get("training", {}) or {}
    params = _training_params_from_config(training_cfg, seed)
    training_config = TrainingConfig.from_dict(params, default_device=str(device), default_seed=seed)
    training_config = TrainingConfig(
        epochs=training_config.epochs,
        batch_size=training_config.batch_size,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        optimizer=training_config.optimizer,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        seed=seed,
        device=str(device),
    )
    checkpoint_path = str(training_cfg.get("checkpoint_path", "results/checkpoints/model.pt"))
    metrics_path = str(training_cfg.get("metrics_path", "results/train_metrics.json"))
    num_workers = int((config.get("data", {}) or {}).get("num_workers", 0))

    seed_everything(seed, deterministic=deterministic)
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    train_loader, val_loader, test_loader = make_dataloaders(
        split,
        batch_size=training_config.batch_size,
        train_shuffle=True,
        seed=seed,
        num_workers=num_workers,
    )
    model = build_model(model_cfg).to(device)
    checkpoint_config = {
        "model": model_cfg,
        "training": training_config.to_dict(),
        "data": data_config_from_dict(config),
        "seed": seed,
    }
    history = fit(
        model,
        train_loader,
        val_loader,
        training_config,
        device=device,
        checkpoint_path=checkpoint_path,
        checkpoint_config=checkpoint_config,
    )
    criterion = torch.nn.CrossEntropyLoss()
    test_metrics = evaluate(model, test_loader, criterion, device)

    # Verify the checkpoint restores identical predictions.
    restored_model, _ = load_model_from_checkpoint(
        checkpoint_path, model_config=model_cfg, device=device
    )
    reference_logits = predict(model, split.x_test, batch_size=training_config.batch_size, device=device)
    restored_logits = predict(
        restored_model, split.x_test, batch_size=training_config.batch_size, device=device
    )
    max_abs_diff = float((reference_logits - restored_logits).abs().max().item())

    environment = get_environment_info(device)
    payload: dict[str, Any] = {
        "environment": environment,
        "config": config,
        "checkpoint_path": checkpoint_path,
        "num_parameters": model.count_parameters(),
        "history": history,
        "final_train_loss": float(history["train_loss"][-1]),
        "final_val_loss": float(history["val_loss"][-1]) if history["val_loss"] else None,
        "final_val_accuracy": float(history["val_accuracy"][-1]) if history["val_accuracy"] else None,
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_accuracy_percent": test_metrics["accuracy"] * 100.0,
        "checkpoint_restore_max_abs_diff": max_abs_diff,
        "checkpoint_predictions_identical": bool(torch.equal(reference_logits.argmax(1), restored_logits.argmax(1))),
    }
    write_json(metrics_path, payload)
    logger.info(
        "training complete: test_loss=%.6f test_accuracy=%.4f (%.2f%%) checkpoint=%s",
        test_metrics["loss"],
        test_metrics["accuracy"],
        test_metrics["accuracy"] * 100.0,
        checkpoint_path,
    )
    return payload


def run_inference_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    """Execute the ``benchmark-inference`` workflow from configuration."""
    seed = int(config.get("seed", 42))
    device, deterministic, num_threads = _configure_runtime(config)
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    split = _prepare_split(config, seed)
    model_cfg = config.get("model", {}) or {}
    training_cfg = config.get("training", {}) or {}
    checkpoint_path = str(training_cfg.get("checkpoint_path", "results/checkpoints/model.pt"))
    inference_cfg = InferenceConfig.from_dict(config.get("inference", {}) or {})
    results_dir = Path(str((config.get("inference", {}) or {}).get("results_dir", "results")))

    model, _ = load_model_from_checkpoint(checkpoint_path, model_config=model_cfg, device=device)
    records = benchmark_inference(
        model,
        split.x_test,
        split.y_test,
        inference_cfg,
        device=device,
    )
    comparisons = compare_inference_strategies(records)
    environment = get_environment_info(device)
    payload = _save_inference_outputs(
        results_dir,
        environment,
        inference_cfg,
        records,
        comparisons,
        extra={
            "checkpoint_path": checkpoint_path,
            "deterministic": deterministic,
            "num_threads": num_threads,
        },
    )
    return payload


def run_experiments(config: dict[str, Any]) -> dict[str, Any]:
    """Run training and inference experiment suites from configuration.

    Saves JSON and CSV results, environment metadata, and a markdown report in
    the configured results directory.
    """
    seed = int(config.get("seed", 42))
    device, deterministic, num_threads = _configure_runtime(config)
    split = _prepare_split(config, seed)
    results_dir = Path(str(config.get("results_dir", "results")))
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("running batch-size experiments")
    batch_records = run_batch_size_experiments(split, config, device, deterministic=deterministic)
    logger.info("running gradient accumulation experiments")
    accum_records = run_gradient_accumulation_experiments(
        split, config, device, deterministic=deterministic
    )
    training_records = batch_records + accum_records
    training_summary = aggregate_repeated_metrics(training_records, group_key="name")
    environment = get_environment_info(device)

    training_payload = {
        "environment": environment,
        "config": config,
        "aggregation": "Mean and sample standard deviation across repeated runs per configuration.",
        "experiments": {
            "batch_size": config.get("batch_sizes", [16, 32, 64, 128]),
            "gradient_accumulation": config.get("gradient_accumulation_experiments", []),
        },
        "records": training_records,
        "summary": training_summary,
    }
    write_json(results_dir / "training_benchmark.json", training_payload)
    write_csv(results_dir / "training_benchmark_raw.csv", training_records)
    write_csv(results_dir / "training_benchmark.csv", training_summary)

    ref_cfg = config.get("reference_training", config.get("training", {})) or {}
    checkpoint_path = str(ref_cfg.get("checkpoint_path", "results/checkpoints/experiment_model.pt"))
    logger.info("training reference model for inference benchmark -> %s", checkpoint_path)
    ref_metrics, ref_artifacts = _train_reference_model(
        split, config, device, deterministic, checkpoint_path
    )
    write_json(results_dir / "reference_training.json", ref_metrics)

    model, _ = load_model_from_checkpoint(checkpoint_path, model_config=config.get("model", {}), device=device)
    inference_cfg = InferenceConfig.from_dict(config.get("inference", {}) or {})
    inference_records = benchmark_inference(
        model, split.x_test, split.y_test, inference_cfg, device=device
    )
    comparisons = compare_inference_strategies(inference_records)
    inference_payload = _save_inference_outputs(
        results_dir,
        environment,
        inference_cfg,
        inference_records,
        comparisons,
        extra={
            "checkpoint_path": checkpoint_path,
            "deterministic": deterministic,
            "num_threads": num_threads,
            "reference_test_accuracy": ref_artifacts["test_metrics"]["accuracy"],
            "reference_test_accuracy_percent": ref_artifacts["test_metrics"]["accuracy"] * 100.0,
        },
    )

    report = generate_comparison_report(
        environment=environment,
        training_summary=training_summary,
        inference_records=inference_records,
        comparisons=comparisons,
        reference_metrics=ref_metrics,
        config=config,
    )
    (results_dir / "report.md").write_text(report, encoding="utf-8")
    logger.info("experiment results written to %s", results_dir)
    return {
        "training": training_payload,
        "inference": inference_payload,
        "reference_training": ref_metrics,
        "report_path": str(results_dir / "report.md"),
    }


def _format_float(value: Any, digits: int = 4) -> str:
    """Format numeric values for markdown tables."""
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def generate_comparison_report(
    environment: dict[str, Any],
    training_summary: list[dict[str, Any]],
    inference_records: list[dict[str, Any]],
    comparisons: dict[str, Any],
    reference_metrics: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> str:
    """Generate a markdown comparison report from actual benchmark results."""
    lines: list[str] = []
    lines.append("# Benchmark Comparison Report")
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    for key in (
        "timestamp_utc",
        "os",
        "python_version",
        "torch_version",
        "numpy_version",
        "scikit_learn_version",
        "cpu_model",
        "cpu_count_logical",
        "ram_total_gib",
        "gpu_models",
        "cuda_available",
        "execution_device",
        "torch_num_threads",
    ):
        lines.append(f"| {key} | {_format_float(environment.get(key))} |")
    lines.append("")

    lines.append("## Training Benchmarks")
    lines.append("")
    lines.append("| Configuration | Batch | Accum | Eff. batch | Repeats | Time (s) | Throughput (samples/s) | Val accuracy (%) | CPU peak RSS (MB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in training_summary:
        lines.append(
            "| {name} | {batch} | {accum} | {eff} | {repeats} | {time} ± {time_std} | "
            "{tp} ± {tp_std} | {acc} ± {acc_std} | {mem} |".format(
                name=row.get("name"),
                batch=row.get("batch_size"),
                accum=row.get("gradient_accumulation_steps"),
                eff=row.get("effective_batch_size"),
                repeats=row.get("repeats"),
                time=_format_float(row.get("training_time_s_mean")),
                time_std=_format_float(row.get("training_time_s_std")),
                tp=_format_float(row.get("throughput_samples_per_sec_mean"), 1),
                tp_std=_format_float(row.get("throughput_samples_per_sec_std"), 1),
                acc=_format_float(row.get("validation_accuracy_percent_mean"), 2),
                acc_std=_format_float(row.get("validation_accuracy_percent_std"), 2),
                mem=_format_float(row.get("cpu_peak_rss_mb_mean"), 1),
            )
        )
    lines.append("")
    lines.append(
        "Training time is wall-clock time for the full fit loop (training + validation). "
        "Throughput is computed over training-only epoch time. CPU peak RSS is the process "
        "high-water mark and is not isolated per configuration."
    )
    lines.append("")

    if reference_metrics is not None:
        lines.append("## Reference Model (Inference Source)")
        lines.append("")
        lines.append(f"- Checkpoint: `{reference_metrics.get('checkpoint')}`")
        lines.append(f"- Test loss: {_format_float(reference_metrics.get('test_loss'), 6)}")
        lines.append(
            f"- Test accuracy: {_format_float(reference_metrics.get('test_accuracy_percent'), 2)}%"
        )
        lines.append("")

    lines.append("## Inference Benchmarks")
    lines.append("")
    lines.append(
        "| Strategy | Batch | Mean latency (ms) | P50 (ms) | P95 (ms) | Throughput (samples/s) | Accuracy (%) | Consistent |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for row in inference_records:
        lines.append(
            "| {strategy} | {batch} | {mean} | {p50} | {p95} | {tp} ± {tp_std} | {acc} | {consistent} |".format(
                strategy=row.get("strategy"),
                batch=row.get("batch_size"),
                mean=_format_float(row.get("per_sample_mean_latency_ms")),
                p50=_format_float(row.get("per_sample_p50_latency_ms")),
                p95=_format_float(row.get("per_sample_p95_latency_ms")),
                tp=_format_float(row.get("throughput_samples_per_sec"), 1),
                tp_std=_format_float(row.get("throughput_std_samples_per_sec"), 1),
                acc=_format_float(row.get("accuracy", 0.0) * 100.0, 2),
                consistent=row.get("consistency", {}).get("allclose"),
            )
        )
    lines.append("")
    lines.append(
        "Latency values in this table are normalized per sample. Per-batch latency values are "
        "stored in `inference_benchmark.json`. Inputs are pre-materialized on the execution "
        "device; these measurements are model-only forward-pass latency."
    )
    lines.append("")
    if comparisons:
        lines.append("## Derived Comparisons")
        lines.append("")
        lines.append("| Comparison | Value |")
        lines.append("|---|---:|")
        for key, value in comparisons.items():
            lines.append(f"| {key} | {_format_float(value)} |")
        lines.append("")

    if inference_records:
        lines.append("## Prediction Consistency")
        lines.append("")
        lines.append("| Strategy | Reference | Allclose | Predictions equal | Max abs logit diff |")
        lines.append("|---|---|---|---|---:|")
        for row in inference_records:
            cons = row.get("consistency", {})
            lines.append(
                f"| {row['strategy']} | {cons.get('reference_strategy')} | "
                f"{cons.get('allclose')} | {cons.get('predictions_equal')} | "
                f"{_format_float(cons.get('max_abs_diff'), 8)} |"
            )
        lines.append("")

    if config is not None:
        lines.append("## Configuration Highlights")
        lines.append("")
        lines.append(f"- epochs: {config.get('training', {}).get('epochs')}")
        lines.append(f"- optimizer: {config.get('training', {}).get('optimizer')}")
        lines.append(f"- learning rate: {config.get('training', {}).get('learning_rate')}")
        lines.append(f"- model hidden dims: {config.get('model', {}).get('hidden_dims')}")
        lines.append(f"- seed: {config.get('seed')}")
        lines.append("")
    return "\n".join(lines)
