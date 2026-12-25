# AGENTS.md — ML Training & Inference Performance Optimization Lab

## 1. Project Briefing

### Project Name
**ML Training & Inference Performance Optimization Lab**

### Repository
`ml-training-inference-optimization`

### Project Objective

Build a reproducible, benchmark-driven machine learning engineering system using Python and PyTorch.

The project demonstrates the ability to develop ML models, construct reliable training and inference pipelines, optimize computational performance, investigate numerical behavior, and validate engineering decisions through measurable experiments.

The system will train a neural network on the Scikit-learn Digits dataset and compare different training and inference execution strategies.

This is an ML systems engineering project, not simply a model-training demonstration.

### Target Engineering Skills

- Python programming and software engineering.
- PyTorch model implementation.
- Training and inference pipeline development.
- Numerical computing with NumPy and PyTorch.
- Memory and computational performance optimization.
- Benchmark design and measurement.
- Reproducibility and experiment management.
- Automated testing and debugging.
- AI coding-agent-assisted development.

### Target Role Alignment

Designed to demonstrate competencies relevant to the **micro1 Junior Machine Learning Engineer** position, particularly model development, training systems, inference systems, numerical computing, and performance optimization.

---

## 2. Instructions for AI Coding Agents

You are working as a Senior Machine Learning Systems Engineer.

Your responsibility is to implement, maintain, test, and improve this repository while following the requirements below.

### General Development Rules

1. Inspect the existing project before modifying files.
2. Understand the architecture before implementing new functionality.
3. Use Python 3.11+ and PyTorch.
4. Prefer modular, reusable, and testable implementations.
5. Follow PEP 8 and use meaningful type hints.
6. Write descriptive function and class docstrings.
7. Handle exceptions explicitly.
8. Avoid unnecessary dependencies and abstractions.
9. Never fabricate benchmark results or test outcomes.
10. Never claim an optimization is faster without measured evidence.
11. Preserve existing working functionality when making changes.
12. Do not introduce unrelated features without justification.

### ML Engineering Rules

- Use deterministic dataset splitting.
- Prevent data leakage between training, validation, and test sets.
- Set random seeds for Python, NumPy, and PyTorch.
- Use configurable model and training parameters.
- Validate tensor dimensions and data types.
- Monitor training loss and validation metrics.
- Check for NaN and Inf values.
- Save complete training checkpoints.
- Verify model predictions after checkpoint restoration.
- Keep training and inference benchmarking separate.
- Warm up models before measuring inference latency.
- Synchronize CUDA operations when measuring GPU performance.
- Report CPU and GPU measurements separately.
- Include hardware and software environment information.
- Clearly distinguish model-only latency from end-to-end latency.

### Performance Measurement Rules

Every benchmark must:

- Use actual execution measurements.
- Include warm-up iterations.
- Perform repeated measurements.
- Report mean and standard deviation where appropriate.
- Report P50 and P95 inference latency.
- Calculate throughput in samples per second.
- Record memory measurements where supported.
- Record the execution device.
- Save results in machine-readable JSON and CSV formats.

Do not assume that gradient accumulation, larger batches, or any other optimization automatically improves performance.

Use controlled experiments and explain observed trade-offs.

### AI Coding Agent Rules

When using OpenCode or another coding agent:

1. Inspect relevant source files before proposing modifications.
2. Explain the purpose of significant implementation changes.
3. Prefer targeted fixes over rewriting working modules.
4. Generate tests for new functionality.
5. Run relevant tests after modifying code.
6. Review generated code for correctness.
7. Identify potential numerical and performance issues.
8. Document meaningful AI-generated suggestions.
9. Never claim that a test was personally verified by the developer unless the developer confirms it.
10. Do not invent development history in engineering documentation.

---

## 3. Core Features

### Feature 1: Dataset Preparation

Use the Scikit-learn Digits dataset.

Requirements:

- Load the dataset programmatically.
- Normalize input features.
- Create deterministic training, validation, and test splits.
- Convert data into PyTorch tensors.
- Implement configurable DataLoaders.
- Support reproducible shuffling.
- Prevent data leakage.

Dataset characteristics:

- 64 input features.
- 10 classification classes.
- 8 × 8 digit images.

### Feature 2: Neural Network Implementation

Implement a configurable Multi-Layer Perceptron (MLP).

Requirements:

- Input dimension: 64.
- Configurable hidden layer dimensions.
- ReLU activation.
- Output dimension: 10.
- Appropriate initialization.
- Support CPU and optional CUDA execution.

Keep model architecture separate from training logic.

### Feature 3: Training Engine

Implement a reusable PyTorch training engine.

Requirements:

- Training loop.
- Validation loop.
- Cross-entropy loss.
- Configurable optimizer.
- Configurable learning rate.
- Configurable batch size.
- Configurable number of epochs.
- Loss and accuracy tracking.
- Gradient management.
- Checkpoint saving.
- Structured logging.

### Feature 4: Training Performance Optimization

Implement experiments comparing:

- Batch sizes: 16, 32, 64, and 128.
- Standard training.
- Gradient accumulation.
- Different effective batch sizes.

Measure:

- Training duration.
- Samples processed per second.
- Validation accuracy.
- Peak memory usage where supported.

Ensure comparisons use clearly documented configurations.

### Feature 5: Inference Performance Optimization

Implement and compare:

**Strategy A — Single-sample inference**
- Process individual samples.
- Measure per-sample latency.

**Strategy B — Batched inference**
- Process multiple samples together.
- Measure throughput and latency.

**Strategy C — Optimized inference**
- Use `torch.inference_mode()`.
- Compare against the appropriate baseline.
- Validate prediction consistency.

Measure:

- P50 latency.
- P95 latency.
- Average latency.
- Throughput.
- Memory consumption where supported.

### Feature 6: Reproducibility and Checkpoint Management

Implement:

- Random seed configuration.
- Model state saving.
- Optimizer state saving.
- Epoch and metric persistence.
- Experiment configuration persistence.
- Checkpoint restoration.
- Training resumption.

Document hardware-dependent reproducibility limitations.

### Feature 7: Benchmarking System

Build a reusable benchmarking framework.

It must:

- Execute configurable experiments.
- Record environment information.
- Measure training performance.
- Measure inference performance.
- Calculate benchmark statistics.
- Export JSON and CSV.
- Generate comparison reports.

### Feature 8: Visualization

Generate plots using actual benchmark results.

Required visualizations:

1. Training time by batch size.
2. Training throughput comparison.
3. Inference latency comparison.
4. Inference throughput comparison.
5. Memory usage comparison.

Never generate charts using invented or placeholder benchmark values.

### Feature 9: Automated Testing

Use pytest.

Required coverage:

- Dataset loading and splitting.
- Model output dimensions.
- Forward-pass correctness.
- Training loss validity.
- Gradient accumulation behavior.
- Checkpoint save and restore.
- Inference consistency.
- Metric calculations.
- Invalid input handling.
- Benchmark result validation.

Tests must work on CPU.

---

## 4. System Architecture

### High-Level Architecture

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

### Component Responsibilities

| Component | Responsibility |
|---|---|
| Data module | Dataset loading and preprocessing |
| Model module | Neural network architecture |
| Training module | Training and validation |
| Checkpoint module | Saving and restoring model state |
| Inference module | Prediction and inference execution |
| Benchmark module | Performance measurements |
| Metrics module | Statistical calculations |
| Reproducibility module | Random seed management |
| Plotting module | Benchmark visualization |
| CLI module | Command-line execution |

### Data Flow

1. Dataset is loaded and preprocessed.
2. Data is divided into training, validation, and test sets.
3. Model is initialized.
4. Training experiments are executed.
5. Checkpoints are saved.
6. Inference experiments load trained checkpoints.
7. Benchmark runner measures performance.
8. Results are exported.
9. Visualization scripts generate reports.

---

## 5. Project Folder Structure

Maintain the following architecture:

```text
ml-training-inference-optimization/
│
├── src/
│   └── mlopt/
│       ├── __init__.py
│       ├── data.py
│       ├── model.py
│       ├── training.py
│       ├── inference.py
│       ├── checkpoint.py
│       ├── benchmarking.py
│       ├── metrics.py
│       ├── reproducibility.py
│       ├── plotting.py
│       └── cli.py
│
├── configs/
│   ├── default.yaml
│   └── experiments.yaml
│
├── scripts/
│   └── run_all.py
│
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_training.py
│   ├── test_inference.py
│   ├── test_checkpoint.py
│   └── test_benchmarking.py
│
├── results/
│   └── .gitkeep
│
├── docs/
│   └── methodology.md
│
├── AGENTS.md
├── engineering-notes.md
├── README.md
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

### Folder Responsibilities

- `src/mlopt/`: Core application implementation.
- `configs/`: Model, training, and experiment configurations.
- `scripts/`: Experiment orchestration.
- `tests/`: Automated correctness and regression tests.
- `results/`: Generated benchmark outputs and reports.
- `docs/`: Technical documentation and methodology.
- `AGENTS.md`: Persistent instructions for coding agents.
- `engineering-notes.md`: Actual development and engineering decision history.

Do not store generated model checkpoints or large benchmark files in Git unless explicitly justified.

---

## 6. Final Deliverables

The project is complete only when the following deliverables exist and work.

### Implementation Deliverables

- [ ] Functional PyTorch neural network.
- [ ] Dataset preparation pipeline.
- [ ] Training and validation engine.
- [ ] Batch-size comparison experiments.
- [ ] Gradient accumulation implementation.
- [ ] Checkpoint management.
- [ ] Inference benchmarking system.
- [ ] Performance metrics calculations.
- [ ] Memory measurement support.
- [ ] JSON and CSV result export.
- [ ] Benchmark visualization.

### Engineering Deliverables

- [ ] Modular Python architecture.
- [ ] Type hints and docstrings.
- [ ] Configuration-driven execution.
- [ ] Reproducible experiments.
- [ ] CPU compatibility.
- [ ] Optional CUDA support.
- [ ] Automated pytest suite.
- [ ] Structured logging.
- [ ] Error handling.

### Documentation Deliverables

- [ ] Professional README.
- [ ] Mermaid architecture diagram.
- [ ] Installation instructions.
- [ ] CLI usage examples.
- [ ] Benchmark methodology.
- [ ] Reproducibility explanation.
- [ ] Actual benchmark results.
- [ ] Known limitations.
- [ ] Engineering notes.
- [ ] Agent instructions.

### Final Verification Commands

The following commands should work from the repository root after installation:

```bash
python -m pip install -e .
python -m pytest -q

python -m mlopt.cli train \
    --config configs/default.yaml

python -m mlopt.cli benchmark-inference \
    --config configs/default.yaml

python -m mlopt.cli run-experiments \
    --config configs/experiments.yaml

python -m mlopt.cli plot \
    --results-dir results/
```

Adjust implementation details if needed, but ensure all documented commands are executable.

---

## 7. Definition of Done

The project must not be considered complete simply because source files have been generated.

Completion requires:

1. The Python package installs successfully.
2. The dataset loads correctly.
3. Model training executes successfully.
4. Validation and testing execute successfully.
5. Checkpoints can be saved and restored.
6. Inference strategies produce valid predictions.
7. Benchmarks generate real measurements.
8. JSON and CSV files contain valid results.
9. Visualization works using generated results.
10. Automated tests pass.
11. README instructions are verified.
12. Known limitations are documented.

### Final Agent Review

Before declaring completion, perform a senior-engineer review.

Look for:

- Incorrect benchmark calculations.
- Data leakage.
- Incorrect gradient accumulation.
- Inconsistent batch-size comparisons.
- Invalid tensor operations.
- Unnecessary memory allocations.
- Incorrect checkpoint restoration.
- Misleading performance claims.
- Missing error handling.
- Tests that do not validate actual behavior.

Fix genuine issues before finalizing.

**Primary engineering principle: Correctness first, reproducibility second, performance optimization third.**

The final project must demonstrate real ML engineering ability, not merely AI-generated code.
