# ML Training & Inference Performance Optimization Lab

A reproducible, benchmark-driven ML engineering project using Python and PyTorch.
It trains a configurable Multi-Layer Perceptron (MLP) on the Scikit-learn Digits
dataset, benchmarks training and inference execution strategies, validates
numerical consistency, and exports machine-readable results and plots.

> **Correctness first, reproducibility second, performance optimization third.**

## Features

- Deterministic, stratified train/validation/test splits with no data leakage.
- Configurable MLP architecture (`64 -> [128, 64] -> 10` by default).
- Reusable training engine with validation, structured logging, finite-value
  checks, and sample-weighted gradient accumulation.
- Complete checkpoint management (model, optimizer, epoch, metrics, history,
  configuration, RNG states) with atomic writes and prediction verification.
- Inference strategies:
  - **A — `single_sample`**: one sample per forward pass with `torch.no_grad()`.
  - **B — `batched`**: batched forward passes with `torch.no_grad()`.
  - **C — `optimized_batched`**: batched forward passes with `torch.inference_mode()`.
- Benchmark framework with warm-up, repeated measurements, mean/std, P50/P95
  latency, throughput, prediction-consistency checks, and memory reporting.
- JSON and CSV result export, comparison report, and five Matplotlib charts
  generated only from measured results.
- Pytest suite covering data, model, training, checkpointing, inference,
  metrics, and benchmark result/plot handling.

## Results at a Glance

Measured on a CPU-only 12th Gen Intel Core i5-1240P with one PyTorch thread
(seed 42; full tables, methodology, and limitations in
[Measured Results](#measured-results)):

- **Training batch-size sweep:** increasing batch size from 16 to 128 reduced
  full-fit time from 1.3829 ± 0.0061 s to 0.3448 ± 0.0148 s and raised
  throughput from 17,619.0 to 79,122.3 samples/s, while validation accuracy at
  20 epochs decreased from 98.26% to 95.49%.
- **Gradient accumulation:** matched the validation accuracy of the equivalent
  standard large batch (96.88% for effective batch 64; 95.49% for effective
  batch 128) but was slower on CPU (e.g., 0.6374 s vs 0.4825 s at effective
  batch 64).
- **Inference:** batched inference reached 1,103,852.1 samples/s vs 40,579.2
  samples/s for single-sample inference (27.20× throughput), with all
  strategies achieving 97.50% test accuracy. `torch.inference_mode()` showed no
  speedup over `torch.no_grad()` in this run (1,035,126.5 vs 1,103,852.1
  samples/s).

## Architecture

```mermaid
flowchart TD
    A["Digits Dataset"] --> B["Data Preparation"]
    B --> C["PyTorch Model"]
    C --> D["Training Engine"]
    D --> E["Checkpoint Manager"]
    E --> F["Inference Engine"]
    F --> G["Benchmark Runner"]

    G --> H["Training Metrics"]
    G --> I["Inference Metrics"]
    G --> J["Memory Metrics"]

    H --> K["Results Storage"]
    I --> K
    J --> K

    K --> L["Visualization"]
    K --> M["Performance Reports"]
```

## Project Structure

```text
ml-training-inference-optimization/
├── src/mlopt/
│   ├── __init__.py
│   ├── data.py             # Digits loading, deterministic splits, DataLoaders
│   ├── model.py            # Configurable MLP
│   ├── training.py         # Training/validation engine, gradient accumulation
│   ├── inference.py        # Inference strategies and benchmarking
│   ├── checkpoint.py       # Save/restore complete training state
│   ├── benchmarking.py     # Experiments, JSON/CSV export, reports
│   ├── metrics.py          # Latency stats, throughput, memory, aggregation
│   ├── reproducibility.py  # Seeding and environment metadata
│   ├── plotting.py         # Plots from real benchmark results
│   └── cli.py              # Command-line interface
├── configs/
│   ├── default.yaml        # Single training / inference benchmark config
│   └── experiments.yaml    # Batch-size, gradient-accumulation, inference suite
├── scripts/run_all.py      # Runs the full documented pipeline
├── tests/                  # Pytest suite (54 tests)
├── results/                # Generated checkpoints, JSON/CSV, report, plots
├── docs/methodology.md     # Benchmark and reproducibility methodology
├── engineering-notes.md    # Development history, problems, decisions, results
├── README.md
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Installation

Requires Python 3.11+ and PyTorch. The repository was developed and executed
with Python 3.12.13 and CPU-only PyTorch 2.16.0+cpu.

```bash
# From the repository root
python3.12 -m venv .venv
source .venv/bin/activate

# CPU-only PyTorch (replace with your platform-appropriate install if needed)
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch

# Install project with runtime and development dependencies in editable mode
python -m pip install -e ".[dev]"
```

The local environment used for the recorded results had a system Python 3.10
default; a Python 3.12 virtual environment was created with `uv` and used for
all commands below. Activate the virtual environment before running commands.

## CLI Usage

All commands are run from the repository root with the virtual environment
activated:

```bash
# 1. Train the default model, validate each epoch, save a checkpoint,
#    evaluate on the test split, and verify checkpoint restoration
python -m mlopt.cli train --config configs/default.yaml

# 2. Benchmark inference strategies using the saved checkpoint
python -m mlopt.cli benchmark-inference --config configs/default.yaml

# 3. Run batch-size, gradient-accumulation, and inference experiments
python -m mlopt.cli run-experiments --config configs/experiments.yaml

# 4. Generate the five charts from measured JSON results
python -m mlopt.cli plot --results-dir results/

# Automated tests
python -m pytest -q

# Full pipeline in one command
python scripts/run_all.py
```

`train` writes `results/train_metrics.json` and
`results/checkpoints/model.pt`. `benchmark-inference` requires a checkpoint
and writes `results/inference_benchmark.{json,csv}`. `run-experiments` writes
training/inference JSON and CSV files, a reference model checkpoint, and
`results/report.md`.

## Configuration

- `configs/default.yaml`: seed, device (`auto`/`cpu`/`cuda`), determinism,
  thread count, data split fractions, model dimensions, training hyperparameters,
  checkpoint paths, and inference benchmark settings.
- `configs/experiments.yaml`: batch-size sweep (`16, 32, 64, 128`), gradient
  accumulation configurations for effective batch sizes `64` and `128`,
  reference model settings for inference benchmarking, and inference settings.

All experiments are configuration-driven; no benchmark values are hardcoded.

## Measured Results

Results below are copied from the recorded run on 2026-12-25 (see
`results/report.md`, `results/training_benchmark.json`,
`results/inference_benchmark.json`, and `engineering-notes.md` for full
details and exact raw data).

### Environment

| Field | Value |
|---|---|
| OS | Linux-6.8.0-149-generic-x86_64-with-glibc2.35 |
| Python | 3.12.13 |
| PyTorch | 2.16.0+cpu |
| NumPy | 2.5.5 |
| Scikit-learn | 1.10.0 |
| CPU | 12th Gen Intel(R) Core(TM) i5-1240P |
| RAM | 15.29 GiB |
| GPU | None available (CPU-only) |
| Threads | 1 (`num_threads: 1`) |
| Seed | 42 |

### Training: batch-size sweep (20 epochs, 3 repeats)

| Batch size | Training time (s) | Throughput (samples/s) | Val accuracy (%) | CPU peak RSS (MB) |
|---:|---:|---:|---:|---:|
| 16 | 1.3829 ± 0.0061 | 17,619.0 ± 41.0 | 98.26 | 416.9 |
| 32 | 0.7752 ± 0.0165 | 32,169.6 ± 728.4 | 97.92 | 417.0 |
| 64 | 0.4772 ± 0.0105 | 54,143.8 ± 1,076.8 | 96.88 | 417.4 |
| 128 | 0.3448 ± 0.0148 | 79,122.3 ± 628.9 | 95.49 | 417.7 |

### Training: gradient accumulation vs standard (20 epochs, 3 repeats)

| Configuration | Batch | Accum | Effective batch | Time (s) | Throughput (samples/s) | Val acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| `standard_bs64` | 64 | 1 | 64 | 0.4825 ± 0.0071 | 53,270.9 ± 1,081.9 | 96.88 |
| `accum_bs32_x2_eff64` | 32 | 2 | 64 | 0.6374 ± 0.0049 | 39,901.6 ± 551.2 | 96.88 |
| `accum_bs16_x4_eff64` | 16 | 4 | 64 | 0.9381 ± 0.0209 | 26,910.3 ± 708.9 | 96.88 |
| `standard_bs128` | 128 | 1 | 128 | 0.3498 ± 0.0221 | 76,937.1 ± 4,591.3 | 95.49 |
| `accum_bs64_x2_eff128` | 64 | 2 | 128 | 0.4323 ± 0.0106 | 60,763.9 ± 1,613.7 | 95.49 |
| `accum_bs32_x4_eff128` | 32 | 4 | 128 | 0.5723 ± 0.0069 | 44,822.4 ± 864.5 | 95.49 |

Gradient accumulation produced the same validation accuracy as the matching
effective batch size, but was slower than standard large-batch training on CPU
because it still executes the smaller micro-batches and extra optimizer/GPU
sync boundaries. Training memory values are process peak RSS (not isolated per
configuration) and were nearly flat across configurations.

### Inference (test set 360 samples, batch 64, 50 warm-up, 2,000 timed calls × 5 repetitions)

| Strategy | Batch | Per-sample mean (ms) | Per-sample P50 (ms) | Per-sample P95 (ms) | Throughput (samples/s) | Accuracy (%) |
|---|---:|---:|---:|---:|---:|---:|
| `single_sample` | 1 | 0.02470 | 0.02135 | 0.04677 | 40,579.2 ± 2,127.2 | 97.50 |
| `batched` | 64 | 0.00091 | 0.00083 | 0.00145 | 1,103,852.1 ± 40,175.3 | 97.50 |
| `optimized_batched` | 64 | 0.00098 | 0.00089 | 0.00151 | 1,035,126.5 ± 111,247.7 | 97.50 |

Observations from this run:

- Batched inference achieved **27.20×** the throughput of single-sample
  inference on CPU.
- `torch.inference_mode()` (`optimized_batched`) did **not** show a speedup
  over `torch.no_grad()` (`batched`) for this tiny MLP in this run; measured
  throughput was about 6% lower and P95 latency about 4% higher. Short runs
  showed run-to-run variation in both directions, so no speedup is claimed.
- All strategies produced identical predicted classes (accuracy 97.50%). Max
  absolute logit difference between single-sample and batched was `3.8e-06`,
  within the `1e-4` tolerance; inference-mode batch logits matched exactly.

### Performance Charts

All charts are generated from the measured JSON results above.

**Training time by batch size**

![Training time by batch size](results/training_time_by_batch_size.png)

**Training throughput comparison**

![Training throughput comparison](results/training_throughput_comparison.png)

**Inference latency comparison**

![Inference latency comparison](results/inference_latency_comparison.png)

**Inference throughput comparison**

![Inference throughput comparison](results/inference_throughput_comparison.png)

**Memory usage comparison**

![Memory usage comparison](results/memory_usage_comparison.png)

### Generated Outputs

`results/` contains:

- `train_metrics.json`
- `training_benchmark.json`, `training_benchmark.csv`, `training_benchmark_raw.csv`
- `inference_benchmark.json`, `inference_benchmark.csv`
- `reference_training.json`
- `report.md`
- `training_time_by_batch_size.png`
- `training_throughput_comparison.png`
- `inference_latency_comparison.png`
- `inference_throughput_comparison.png`
- `memory_usage_comparison.png`
- `checkpoints/` (model checkpoints, intentionally git-ignored)

## Reproducibility

- Seeds are set for Python, NumPy, and PyTorch; data splitting is stratified
  and deterministic; training loaders use a seeded generator.
- Deterministic algorithms are requested (`torch.use_deterministic_algorithms`
  with `warn_only=True`, cuDNN deterministic/benchmark disabled) and benchmarks
  record the environment, device, and thread count.
- Bitwise reproducibility is hardware-, driver-, BLAS-, and thread-dependent.
  CPU results were measured with `torch.set_num_threads(1)`.
- Checkpoints include model, optimizer, epoch, metrics, configuration, history,
  and RNG states. Resumption restores all saved state; however, a fresh
  `DataLoader` restarts its seeded shuffle sequence, so resumed training is not
  guaranteed to be bitwise identical to uninterrupted training.
- Checkpoints are stored per-epoch at `results/checkpoints/` and ignored by Git.

## Known Limitations

- Digits is small (1,797 samples); results do not imply scalability to larger
  datasets or models.
- CPU-only measurements; no CUDA performance claims are made.
- MLP architecture only; no CNN or transformer comparisons.
- CPU memory is reported as process peak RSS (a lifetime high-water mark), not
  isolated per-configuration peak memory; on this tiny workload memory values
  are near-constant and should not be over-interpreted.
- Inference latency is model-only (inputs pre-materialized on device); data
  loading, preprocessing, host-to-device transfer, and batching/queueing
  latency are excluded. Single-sample measurements include per-call framework
  dispatch overhead inherent to that execution strategy.
- Training comparisons use a fixed epoch budget; larger batches were faster but
  reached slightly lower validation accuracy at 20 epochs in the batch-size
  sweep.
- Training repeats are 3 and inference repeats are 5; fine-grained timing noise
  remains visible, especially for the sub-millisecond batched inference path.
- Gradient accumulation correctness was verified on CPU with tests; mixed
  precision and GPU-specific accumulation behavior were not evaluated.
- `results/train_metrics.json` was captured before the inference configuration
  was expanded, so its embedded `config.inference` records the earlier 20
  warm-up / 200 timed-call settings while the final benchmark uses 50 / 2,000.
  Its training metrics and model weights match the final reference run; the
  metadata was left unchanged to preserve the original run's provenance.

## Documentation

- [`docs/methodology.md`](docs/methodology.md) — experimental methodology,
  timing definitions, statistics, and reproducibility notes.
- [`engineering-notes.md`](engineering-notes.md) — chronological development
  record, problems and resolutions, AI-agent suggestions with decisions,
  engineering decisions, measured benchmark tables, automated test evidence,
  observations, and final agent review.
- `AGENTS.md` — project specification and AI-agent instructions.
