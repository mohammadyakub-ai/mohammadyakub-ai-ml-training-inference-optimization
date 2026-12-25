"""Command-line interface for training, benchmarking, experiments, and plotting."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Sequence

from mlopt.benchmarking import (
    load_yaml_config,
    run_experiments,
    run_inference_pipeline,
    run_training_pipeline,
)
from mlopt.checkpoint import CheckpointError
from mlopt.plotting import plot_all

logger = logging.getLogger("mlopt.cli")


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structured logging to stderr."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stderr,
        force=True,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all documented subcommands."""
    parser = argparse.ArgumentParser(
        prog="mlopt",
        description="ML training and inference performance optimization lab.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a model and save a checkpoint.")
    train_parser.add_argument("--config", required=True, help="Path to training YAML config.")

    inference_parser = subparsers.add_parser(
        "benchmark-inference", help="Benchmark inference strategies using a saved checkpoint."
    )
    inference_parser.add_argument("--config", required=True, help="Path to config YAML.")

    experiments_parser = subparsers.add_parser(
        "run-experiments", help="Run training and inference benchmark suites."
    )
    experiments_parser.add_argument("--config", required=True, help="Path to experiments YAML config.")

    plot_parser = subparsers.add_parser("plot", help="Generate plots from benchmark results.")
    plot_parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory containing benchmark JSON results (default: results).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Optional argument sequence (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success, 1 on handled errors).
    """
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            config = load_yaml_config(args.config)
            payload = run_training_pipeline(config)
            logger.info(
                "train finished: test_accuracy=%.4f checkpoint=%s",
                payload["test_accuracy"],
                payload["checkpoint_path"],
            )
        elif args.command == "benchmark-inference":
            config = load_yaml_config(args.config)
            payload = run_inference_pipeline(config)
            logger.info(
                "inference benchmark finished: %d strategies, results in %s",
                len(payload["records"]),
                config.get("inference", {}).get("results_dir", "results"),
            )
        elif args.command == "run-experiments":
            config = load_yaml_config(args.config)
            run_experiments(config)
            logger.info("all experiments finished")
        elif args.command == "plot":
            paths = plot_all(args.results_dir)
            logger.info("generated %d plots", len(paths))
        else:  # pragma: no cover - argparse enforces choices
            parser.error(f"Unknown command: {args.command}")
    except (FileNotFoundError, ValueError, RuntimeError, CheckpointError) as exc:
        logger.error("Command failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
