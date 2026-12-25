#!/usr/bin/env python3
"""Run the complete benchmark pipeline using documented CLI commands."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(command: list[str], cwd: Path) -> None:
    """Execute a command, streaming output, and raise on failure."""
    print(f"\n$ {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    """Execute training, inference benchmark, experiments, and plotting."""
    repo_root = Path(__file__).resolve().parents[1]
    python = sys.executable
    commands = [
        [python, "-m", "mlopt.cli", "train", "--config", "configs/default.yaml"],
        [python, "-m", "mlopt.cli", "benchmark-inference", "--config", "configs/default.yaml"],
        [
            python,
            "-m",
            "mlopt.cli",
            "run-experiments",
            "--config",
            "configs/experiments.yaml",
        ],
        [python, "-m", "mlopt.cli", "plot", "--results-dir", "results/"],
    ]
    for command in commands:
        run(command, cwd=repo_root)
    print("\nAll pipeline steps completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
