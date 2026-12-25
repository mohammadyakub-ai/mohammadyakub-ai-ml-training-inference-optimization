"""Reproducibility helpers and execution environment reporting.

This module centralizes random-seed management for Python, NumPy, and PyTorch
and collects hardware/software metadata used to contextualize benchmark results.
"""

from __future__ import annotations

import datetime as _dt
import logging
import os
import platform
import random
import subprocess
import sys
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch random number generators.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, request deterministic PyTorch algorithms and
            disable cuDNN benchmarking.

    Raises:
        ValueError: If ``seed`` is negative or not an integer.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Required by cuBLAS for deterministic CUDA matrix multiplications.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve a device specification to a concrete ``torch.device``.

    Args:
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, or a device string such as
            ``"cuda:0"``.

    Returns:
        Resolved ``torch.device``.

    Raises:
        ValueError: If the device string is unsupported or CUDA is requested
            but unavailable.
    """
    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA device requested but CUDA is not available")
        return device

    if not isinstance(device, str):
        raise ValueError(f"device must be a string or torch.device, got {type(device).__name__}")

    normalized = device.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "cuda" or normalized.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError("CUDA device requested but CUDA is not available")
        return torch.device(normalized)
    raise ValueError(f"Unsupported device specification: {device!r}")


def _read_cpu_model() -> str:
    """Read the CPU model name from platform metadata or /proc/cpuinfo."""
    cpuinfo = "/proc/cpuinfo"
    if os.path.exists(cpuinfo):
        try:
            with open(cpuinfo, encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            logger.debug("Could not read %s", cpuinfo, exc_info=True)
    return platform.processor() or platform.machine() or "unknown"


def _read_total_ram_gib() -> float | None:
    """Read total system RAM in GiB from /proc/meminfo when available."""
    meminfo = "/proc/meminfo"
    if not os.path.exists(meminfo):
        return None
    try:
        with open(meminfo, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kib = int(line.split()[1])
                    return round(kib / (1024.0 * 1024.0), 2)
    except (OSError, ValueError, IndexError):
        logger.debug("Could not read total RAM from %s", meminfo, exc_info=True)
    return None


def _nvidia_smi_gpu_names() -> list[str]:
    """Query GPU names via nvidia-smi as a fallback when torch sees no CUDA."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if output.returncode != 0:
        return []
    return [line.strip() for line in output.stdout.splitlines() if line.strip()]


def get_environment_info(device: str | torch.device | None = None) -> dict[str, Any]:
    """Collect software and hardware metadata for benchmark context.

    Args:
        device: Optional device to report as the execution device.

    Returns:
        A JSON-serializable dictionary describing the environment.
    """
    gpu_names: list[str] = []
    if torch.cuda.is_available():
        gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not gpu_names:
        gpu_names = _nvidia_smi_gpu_names()

    try:
        import sklearn

        sklearn_version = sklearn.__version__
    except ImportError:  # pragma: no cover - dependency is declared
        sklearn_version = "not installed"

    resolved_device: str | None = None
    if device is not None:
        try:
            resolved_device = str(resolve_device(device))
        except ValueError:
            resolved_device = str(device)

    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "platform": sys.platform,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn_version,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cpu_model": _read_cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gib": _read_total_ram_gib(),
        "gpu_models": gpu_names,
        "execution_device": resolved_device,
        "torch_num_threads": torch.get_num_threads(),
    }
