# Engineering Notes — ML Training & Inference Performance Optimization Lab

## Project Information

| Field | Details |
|---|---|
| Project | ML Training & Inference Performance Optimization Lab |
| Repository | ml-training-inference-optimization |
| Framework | PyTorch 2.16.0+cpu |
| Language | Python 3.12.13 (project requires >=3.11) |
| Dataset | Scikit-learn Digits |
| Development approach | AI-assisted ML systems engineering |
| Status | Implementation, automated verification, and benchmarks complete; developer personal verification pending |

---

## 1. Development Progress

Chronological record of actual work performed on 2026-12-25.

| Date | Component | Work Completed | Status |
|---|---|---|---|
| 2026-12-25 | Environment inspection | Inspected repository (only `AGENTS.md`, `engineering-notes.md`), Python, installed packages, CPU/RAM. Found system Python 3.10.12 and broken system Matplotlib/NumPy combination. | Completed |
| 2026-12-25 | Project setup | Created Python 3.12.13 `.venv` with `uv`, installed CPU PyTorch + dependencies, created `pyproject.toml`, `requirements.txt`, configs, `.gitignore`, and package layout. Installed editable package with `pip install -e .`. | Completed |
| 2026-12-25 | Dataset | Implemented `data.py`: Digits loading, fixed `/16.0` normalization, deterministic stratified splits, split indices, seeded DataLoaders, tensor batch validation. | Completed (automated tests) |
| 2026-12-25 | Model | Implemented `model.py`: configurable MLP, ReLU, Kaiming/Xavier initialization, strict input validation, CPU/CUDA device movement. | Completed (automated tests) |
| 2026-12-25 | Training | Implemented `training.py`: reusable train/validation loops, Adam/SGD, structured logging, finite-loss/parameter checks, sample-weighted gradient accumulation, per-epoch checkpoints, resumable history. | Completed (automated tests) |
| 2026-12-25 | Checkpointing | Implemented `checkpoint.py`: atomic save, full state (model, optimizer, epoch, metrics, config, history, RNG), validated restore, metadata helper. | Completed (automated tests) |
| 2026-12-25 | Inference | Implemented `inference.py`: single-sample, batched, and `inference_mode` batched strategies; model-only latency timing; warm-up/repetitions; consistency validation; full-split accuracy. | Completed (automated tests) |
| 2026-12-25 | Benchmarking | Implemented `benchmarking.py`: batch-size sweep, gradient-accumulation suite, reference model/training, inference benchmark, JSON/CSV export, markdown comparison report, environment capture. | Completed |
| 2026-12-25 | Visualization | Implemented `plotting.py`: five required charts generated from measured JSON results only. | Completed; plots generated from executed results |
| 2026-12-25 | CLI & orchestration | Implemented `cli.py` (`train`, `benchmark-inference`, `run-experiments`, `plot`) and `scripts/run_all.py`. | Completed; executed |
| 2026-12-25 | Testing | Implemented initial 48 pytest cases across six test files; executed suite (`48 passed`). | Completed (automated; developer verification pending) |
| 2026-12-25 | Benchmarks | Executed `train`, `benchmark-inference`, `run-experiments`, and `plot` with real measurements. Recorded results below. | Completed |
| 2026-12-25 | Documentation | Wrote README, methodology, and updated these engineering notes with measured data. | Completed (agent-authored; developer review pending) |
| 2026-12-25 | Review pass | Added A-010/A-011 (cycle batch prebuild, single-read checkpoint loading), reran benchmarks/plots, and synchronized README/notes with final results. | Completed (48 tests pass at that step; developer review pending) |
| 2026-12-25 | Release cleanup | Initialized local Git repository (no commit); updated README dev install and `.gitignore` temp rules; corrected metadata docs and benchmark rounding; removed unused `load_digits_tensors` alias; added finite-value validation for training/inference configs and 6 targeted tests; documented `train_metrics.json` provenance limitation without altering results. | Completed (54 tests pass; uncommitted) |

---

## 2. Problems Encountered

### P-001 — Default Python and system Matplotlib incompatible with environment

**Problem ID:** P-001

**Date:** 2026-12-25

**Component:** Development environment / dependency setup

**Problem Description:**
The repository had no code. The system default `python3` was Python 3.10.12, while the project specification requires Python 3.11+. Importing Matplotlib from system `dist-packages` failed under the installed NumPy 2.0.1.

**Expected Behavior:**
Python 3.11+ environment with working PyTorch, NumPy, scikit-learn, Matplotlib, PyYAML, and pytest.

**Actual Behavior:**
`import matplotlib` raised `AttributeError: _ARRAY_API not found` and `ImportError: numpy.core.multiarray failed to import`. System Matplotlib was version 3.5.1; NumPy was 2.0.1.

**Root Cause:**
System Matplotlib 3.5.1 was compiled against NumPy 1.x ABI while NumPy 2.0.1 was installed. Additionally, the default interpreter version (3.10) was below the specified minimum (3.11).

**Investigation:**
Checked `python3 --version`, `pip list`, package locations, and import errors. Verified `/usr/bin/python3.11` existed but lacked PyTorch/dependencies, and `uv` had a downloadable Python 3.12.13. Verified network access to PyPI.

**Resolution:**
Created `.venv` with CPython 3.12.13 using `uv`, installed CPU-only PyTorch 2.16.0+cpu and compatible packages (numpy 2.5.5, matplotlib 3.11.2, scikit-learn 1.10.0, PyYAML 6.0.5, pytest 9.2.0). Installed the project editable with the virtualenv's `pip`.

**Verification:**
All imports succeeded; editable install succeeded; `python -m pytest -q` ran under the venv.

**Status:** Resolved

---

### P-002 — Pytest failed loading external ROS plugins via inherited PYTHONPATH

**Problem ID:** P-002

**Date:** 2026-12-25

**Component:** Pytest configuration

**Problem Description:**
Running `.venv/bin/python -m pytest -q` failed before collecting tests with `Error while loading plugin "pytest11"` and `ModuleNotFoundError: No module named 'lark'`.

**Expected Behavior:**
Pytest runs the project test suite without importing unrelated system ROS packages.

**Actual Behavior:**
Pytest auto-discovered `pytest11` entry-point plugins from `/opt/ros/humble/lib/python3.10/site-packages` (present via inherited `PYTHONPATH`), and plugin import failed because ROS dependencies such as `lark` are not installed.

**Root Cause:**
The shell environment sets `PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:...`. Pytest auto-loads `pytest11` entry-point plugins from all distributions on `sys.path`, including these Python 3.10 ROS packages.

**Investigation:**
Reproduced error; confirmed with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` that tests themselves pass; inspected `importlib.metadata.entry_points(group="pytest11")`, which listed `launch_testing`, `launch_ros`, `ament_*` plugins.

**Resolution:**
Added explicit plugin exclusions to `[tool.pytest.ini_options] addopts` in `pyproject.toml`:
`-p no:launch_testing -p no:launch_ros -p no:ament_flake8 -p no:ament_lint -p no:ament_copyright -p no:ament_xmllint -p no:ament_pep257`.
Documented that users may alternatively unset `PYTHONPATH` for the project shell.

**Verification:**
`source .venv/bin/activate && python -m pytest -q` → 48 passed.

**Status:** Resolved

---

### P-003 — High timing variance in the initial inference benchmark

**Problem ID:** P-003

**Date:** 2026-12-25

**Component:** Inference benchmarking configuration

**Problem Description:**
The first inference benchmark configuration used 20 warm-up calls, 200 timed calls, and 5 repetitions. Across two actual runs, the optimized/batched throughput ratio varied from >1 in `benchmark-inference` to ~0.89 in `run-experiments`, with high throughput standard deviation.

**Expected Behavior:**
Repeated measurements should be stable enough to distinguish strategy effects or demonstrate that no reliable effect exists.

**Actual Behavior:**
Total timed duration per strategy was only tens of milliseconds, and repeated runs showed inconsistent direction for `inference_mode` vs `no_grad` on the tiny MLP.

**Root Cause:**
Sub-millisecond batched forward passes over a very short total timed window are sensitive to OS scheduling and CPU frequency effects; 200 batch calls × ~0.06 ms ≈ 12 ms per repetition.

**Investigation:**
Examined raw JSON latency distributions and repetition throughputs; observed standard deviations of ~10% and differing ratio direction across runs. Increased warm-up to 50 and measurement calls to 2,000 per repetition (5 repetitions), yielding ~0.6 s per strategy; reran all benchmarks.

**Resolution:**
Updated `configs/default.yaml` and `configs/experiments.yaml` to `warmup_iterations: 50`, `measurement_iterations: 2000`, `repetitions: 5`. Kept actual results even though `inference_mode` still did not outperform `no_grad`; no performance claim is made without evidence.

**Verification:**
Reran `benchmark-inference`, `run-experiments`, and plotting. Recorded measurements in section 6. Even with longer runs, the final `optimized_vs_batched_throughput_ratio` was 0.938 (prior runs showed ~0.91 and ~1.02), so results and limitations are reported honestly without claiming a speedup.

**Status:** Resolved (configuration improved; no speedup observed and reported as such)

---

## 3. AI Coding Agent Suggestions

### A-001 — Use a Python 3.12 virtual environment with compatible packages

**Suggestion ID:** A-001

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Environment setup

**Problem Being Addressed:**
System Python is 3.10 (below project requirement) and system Matplotlib is incompatible with NumPy 2.

**AI Agent Suggestion:**
Create a project-local `.venv` with Python 3.12.13 via `uv`, install CPU PyTorch from the PyTorch CPU index, install compatible scientific packages, and install the package editable.

**Technical Reasoning:**
Meets Python >=3.11 requirement, isolates the project from broken system packages, and keeps CPU-only install smaller.

**Evaluation:**
Technically correct and worked in this environment.

**Decision:** Accepted

**Reason:**
Environment now runs all required libraries and tests reproducibly.

**Implementation Evidence:**
`.venv` created with CPython 3.12.13; `pyproject.toml` requires `>=3.11`; documented in README.

---

### A-002 — Normalize Digits by fixed `/16.0` instead of fitting a scaler on splits

**Suggestion ID:** A-002

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Data preparation

**Problem Being Addressed:**
Prevent data leakage while normalizing input features.

**AI Agent Suggestion:**
Scale pixel values by the known dataset maximum (`16.0`) rather than fitting statistics on the training set or full dataset.

**Technical Reasoning:**
Scikit-learn Digits pixel values are in `[0, 16]`; fixed scaling needs no fitted statistics, preventing any test/validation information from entering preprocessing.

**Evaluation:**
Technically correct and simple; loses adaptive standardization benefits, which are unnecessary for this dataset.

**Decision:** Accepted

**Reason:**
Eliminates leakage risk and keeps preprocessing deterministic.

**Implementation Evidence:**
`src/mlopt/data.py` (`PIXEL_SCALE = 16.0`), tests in `tests/test_data.py` verify `[0, 1]` range and deterministic splits.

---

### A-003 — Sample-weighted gradient accumulation for exact equivalence

**Suggestion ID:** A-003

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Training engine

**Problem Being Addressed:**
Naive `loss / accum_steps` accumulation does not exactly match a large batch when the final group has fewer or differently sized batches.

**AI Agent Suggestion:**
Backpropagate `loss * batch_size` per micro-batch (summed loss), track total samples in the accumulation group, and divide accumulated gradients by that sample count before the optimizer step.

**Technical Reasoning:**
For equal micro-batch sizes this equals `(sum of mean losses)/accum_steps`; for partial final groups it yields the exact sample mean gradient of the group.

**Evaluation:**
Technically correct; verified with tests for equal batches and partial final batch (30 samples, micro-batch 8, accumulation 4 vs single batch 30).

**Decision:** Accepted

**Reason:**
Provides mathematically exact accumulation semantics and a clean correctness test target.

**Implementation Evidence:**
`src/mlopt/training.py` (`train_one_epoch`), tests in `tests/test_training.py` (`test_gradient_accumulation_matches_large_batch`).

---

### A-004 — Atomic checkpoint writes with full RNG and optimizer state

**Suggestion ID:** A-004

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Checkpoint management

**Problem Being Addressed:**
Need complete, resumable checkpoints and protection against partial writes.

**AI Agent Suggestion:**
Save format version, timestamp, model, optimizer, epoch, metrics, config, history, extra metadata, and Python/NumPy/PyTorch RNG states; write to a temporary file and `os.replace`; validate on load and provide typed `CheckpointError`.

**Technical Reasoning:**
Complete state enables restoration/resumption; atomic replace avoids corrupt checkpoints on interrupted writes; validation surfaces incompatibilities explicitly.

**Evaluation:**
Correct and implemented. Tests cover roundtrip, optimizer state, RNG restoration, malformed files, missing files, and architecture mismatch.

**Decision:** Accepted

**Reason:**
Directly satisfies Feature 6 and error-handling requirements.

**Implementation Evidence:**
`src/mlopt/checkpoint.py`, `tests/test_checkpoint.py`, checkpoint verification in `run_training_pipeline` (max abs diff 0.0, predictions identical).

---

### A-005 — Define inference metrics as model-only latency with explicit per-sample normalization

**Suggestion ID:** A-005

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Inference benchmarking

**Problem Being Addressed:**
Need comparable latency/throughput metrics between single-sample and batched execution without hiding what is measured.

**AI Agent Suggestion:**
Pre-materialize inputs on the execution device, time only forward calls with warm-up and multiple repetitions, record per-batch latency for batched strategies, derive per-sample latency by dividing by batch size, and store both along with scope metadata. Clearly document exclusion of data loading/H2D transfer/end-to-end overhead.

**Technical Reasoning:**
Isolates model compute performance; per-sample normalization allows comparison across batch sizes; storing batch-level latency and latency scope preserves transparency.

**Evaluation:**
Technically correct. Caveat documented: per-sample percentiles for batched strategies are scaled batch percentiles, not independent per-sample timings.

**Decision:** Accepted

**Reason:**
Provides meaningful, auditable measurements and avoids conflating model latency with end-to-end latency.

**Implementation Evidence:**
`src/mlopt/inference.py`, `docs/methodology.md` sections 6–7, results in section 6.3.

---

### A-006 — Process peak RSS plus CUDA memory counters rather than fabricated memory estimates

**Suggestion ID:** A-006

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Memory measurement

**Problem Being Addressed:**
Requirement to record memory consumption where supported without adding heavy profiling dependencies.

**AI Agent Suggestion:**
Read `/proc/self/status` (VmRSS/VmHWM) with `resource.getrusage` fallback for CPU; use PyTorch CUDA allocation counters when CUDA is active; report `None` when unsupported.

**Technical Reasoning:**
Uses OS/torch data without dependencies; clearly marks unsupported GPU values as `None`.

**Evaluation:**
Correct as implemented, but CPU peak RSS is a process-lifetime high-water mark, so training/inference runs within one process are not memory-isolated and show nearly constant values.

**Decision:** Modified

**Reason:**
Accepted the measurement approach with an explicit documented limitation (not isolated per-configuration memory). Subprocess-per-experiment isolation was considered to obtain per-config peaks but not implemented in this iteration.

**Implementation Evidence:**
`src/mlopt/metrics.py` (`get_memory_snapshot`), memory columns in result JSON/CSV, limitation in README and section 9.

---

### A-007 — Disable inherited ROS pytest plugins in project config

**Suggestion ID:** A-007

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Test configuration

**Problem Being Addressed:**
Pytest auto-loaded unrelated ROS plugins via inherited `PYTHONPATH`, failing collection.

**AI Agent Suggestion:**
Add `-p no:<plugin>` for the specific ROS entry-point plugins in `pyproject.toml`.

**Technical Reasoning:**
Allows documented `python -m pytest -q` to work in the current shell without requiring users to modify global environment permanently; harmless if plugins are absent.

**Evaluation:**
Worked: 48 tests collected and passed.

**Decision:** Accepted

**Reason:**
Targeted fix preserving test execution in the current environment.

**Implementation Evidence:**
`pyproject.toml` `[tool.pytest.ini_options]`, P-002, test output 48 passed.

---

### A-008 — Use stdlib JSON/CSV and do not add pandas as a runtime dependency

**Suggestion ID:** A-008

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Result export

**Problem Being Addressed:**
Need machine-readable JSON/CSV export; pandas was initially installed for exploratory environment setup.

**AI Agent Suggestion (initial consideration):** Use pandas DataFrames for CSV export.
**Revised/rejected proposal:** Use Python standard library `json` and `csv` instead.

**Technical Reasoning:**
The result schemas are simple lists of flat records; stdlib keeps runtime dependencies minimal per AGENTS.md rule 8 and avoids an unnecessary pandas dependency.

**Evaluation:**
Stdlib implementation covers nested record flattening and preserves list values as JSON strings in CSV.

**Decision:** Rejected (pandas dependency); alternative (stdlib) accepted.

**Reason:**
Avoid unnecessary dependency while satisfying export requirements.

**Implementation Evidence:**
`src/mlopt/benchmarking.py` (`write_json`, `write_csv`); `requirements.txt`/`pyproject.toml` do not include pandas; export tested in `tests/test_benchmarking.py`.

---

### A-009 — Consider subprocess isolation for per-configuration CPU memory

**Suggestion ID:** A-009

**Date:** 2026-12-25

**Agent:** OpenCode

**Component:** Memory benchmarking

**Problem Being Addressed:**
In-process peak RSS is cumulative and not meaningful for comparing configurations.

**AI Agent Suggestion:**
Run each training benchmark configuration in a separate subprocess to obtain isolated peak RSS.

**Technical Reasoning:**
A fresh process per config gives a per-config `ru_maxrss`/VmHWM high-water mark.

**Evaluation:**
Technically valid, but adds orchestration complexity, serialization, and longer runtimes for a tiny workload whose memory differences are near zero; not needed to satisfy correctness or reporting requirements.

**Decision:** Rejected (deferred)

**Reason:**
Scope/complexity trade-off; documented the in-process limitation instead of over-engineering.

**Implementation Evidence:**
Limitation documented in README, `docs/methodology.md` section 8, and section 9 below.

---

### A-010 — Prebuild only one unique cycle of inference batches

**Suggestion ID:** A-010

**Date:** 2026-12-25

**Agent:** OpenCode (senior-engineer review pass)

**Component:** Inference benchmarking memory behavior

**Problem Being Addressed:**
The initial timing helper prebuilt one input tensor for every warm-up and
measurement step (`50 + 2000 = 2050` tensors, roughly 32 MB for batch 64),
which was unnecessary and inflated process peak RSS across strategies during
the same process. In the prior recorded run, process peak RSS rose from 419.8
to 453.1 to 485.4 MB across strategies.

**AI Agent Suggestion:**
Since batch start offsets repeat after `N / gcd(N, batch_size)` steps (45
unique batches for N=360, batch 64), prebuild only that unique cycle and index
into it for warm-up and measurement. This keeps input creation and H2D transfer
outside timing while avoiding per-call tensor allocations.

**Technical Reasoning:**
The cycled batch sequence is identical mathematically, but memory allocated for
mock inputs drops by ~45×; repeated references can re-index the same tensors.

**Evaluation:**
Correct; tests pass. After rerunning inference benchmarks in a fresh process,
the strategy peak RSS sequence became 419.8 → 420.3 → 420.6 MB, consistent
with removal of the large per-call batch list (other cumulative process
allocations still exist, so per-strategy isolation remains a limitation).

**Decision:** Accepted

**Reason:**
Removes an unnecessary allocation and reduces contamination of memory
measurements without changing measurement semantics.

**Implementation Evidence:**
`src/mlopt/inference.py` (`_build_cycle_batches`), test suite 48 passed,
final recorded measurements in section 6.3.

---

### A-011 — Avoid double-reading checkpoints when building inference models

**Suggestion ID:** A-011

**Date:** 2026-12-25

**Agent:** OpenCode (senior-engineer review pass)

**Component:** Inference model loading

**Problem Being Addressed:**
`load_model_from_checkpoint` previously called `load_checkpoint` twice (once to
inspect payload config, once to populate model), reading the checkpoint file and
allocating tensors twice.

**AI Agent Suggestion:**
Read the checkpoint once, build the model from payload config, load
`payload["model_state_dict"]` directly with error wrapping as `CheckpointError`,
then move model to device and set eval mode.

**Technical Reasoning:**
Same validation and behavior with one file read and one tensor allocation.

**Evaluation:**
Correct; tests for checkpoint roundtrip and architecture mismatch pass.

**Decision:** Accepted

**Reason:**
Targeted removal of redundant I/O/allocation from the review pass.

**Implementation Evidence:**
`src/mlopt/inference.py` (`load_model_from_checkpoint`), `tests/test_inference.py`,
`tests/test_checkpoint.py` pass.

---

## 4. Engineering Decisions

| Decision ID | Decision | Alternatives Considered | Reason |
|---|---|---|---|
| D-001 | Use PyTorch | TensorFlow | Direct control over training/inference and specified by project |
| D-002 | Use Scikit-learn Digits | MNIST | Small dataset for rapid reproducible CPU experiments (specified) |
| D-003 | CPU default, optional CUDA | GPU-only | Accessibility and reproducibility; environment is CPU-only |
| D-004 | Use pytest | Manual testing | Automated correctness validation required by spec |
| D-005 | Python 3.12 `.venv` via `uv` | System Python 3.10 | Meets >=3.11 requirement and avoids broken system Matplotlib |
| D-006 | Fixed `/16.0` feature scaling | Fit `StandardScaler`/`MinMaxScaler` | Prevents data leakage; no fitted preprocessing state |
| D-007 | Stratified deterministic splits 64/16/20 (approx.) | Random split | Preserves class balance; deterministic via seed |
| D-008 | Sample-weighted gradient accumulation | `loss / grad_accum_steps` | Exact equivalence to large batch incl. partial final group |
| D-009 | Adam default (plain SGD option) | SGD with momentum default | Common stable default for small MLP; SGD available for comparison |
| D-010 | Model-only inference latency, pre-materialized inputs | End-to-end request timing | Isolates compute and avoids I/O noise; end-to-end excluded and documented |
| D-011 | Fixed inference batch from cycled test samples | Last partial batch included | Makes every timed call exactly `batch_size`, removing batch-shape noise |
| D-012 | Process peak RSS for CPU memory | Subprocess isolation / profiler | Avoids extra dependencies/complexity; limitation documented |
| D-013 | `torch.set_num_threads(1)` for benchmarks | Default multithreading (12) | Reduces CPU scheduling variance for tiny batches; documented |
| D-014 | Report per-sample latency for all strategies | Report only batch latency | Enables cross-strategy comparison; batch latency also retained in JSON |
| D-015 | Atomic checkpoint writes with `format_version` | Direct `torch.save` | Safer persistence and explicit compatibility checks |
| D-016 | Result export with stdlib JSON/CSV | pandas | Fewer dependencies; sufficient for schema |
| D-017 | Plots read only generated JSON results | Hardcoded/illustrative data | Prevents invented chart values; fails clearly if results are missing |

Trade-off observations after implementation:

- Fixed epoch comparisons mean larger batches finish faster but may not reach the
  same validation accuracy within the same epoch count (observed in section 6.4).
- Gradient accumulation preserves effective-batch accuracy but adds compute
  overhead on CPU compared with standard large batches.
- Batching dominates inference performance for this tiny MLP, while
  `inference_mode` shows no reliable gain at this scale.
- Single-thread execution reduces timing variance but is not a claim about
  multi-threaded peak performance.

---

## 5. Changes Accepted or Rejected

| Change | Agent Suggestion | Decision | Reason | Verification |
|---|---|---|---|---|
| Create Python 3.12 venv with CPU PyTorch | A-001 | Accepted | Meets Python version and fixes NumPy/Matplotlib ABI conflict | Imports, editable install, pytest pass |
| Fixed `/16.0` normalization | A-002 | Accepted | No leakage, deterministic | Data tests |
| Sample-weighted gradient accumulation | A-003 | Accepted | Exact large-batch gradient equivalence | Gradient accumulation tests pass |
| Atomic full-state checkpoints | A-004 | Accepted | Complete resumption and safer writes | Checkpoint tests, restore diff 0.0 |
| Model-only latency with per-sample normalization | A-005 | Modified/Accepted | Clear comparable metrics, explicit scope | Inference tests and recorded results |
| Process peak RSS + CUDA memory counters | A-006 | Modified/Accepted | No fabricated memory data; explicit limitation | Memory snapshot tests, benchmark JSON |
| Disable ROS pytest plugins in addopts | A-007 | Accepted | Makes documented pytest command work | `48 passed` |
| Use pandas for CSV export | A-008 | Rejected | Unnecessary dependency; stdlib sufficient | CSV roundtrip test |
| Subprocess isolation for per-config memory | A-009 | Rejected (deferred) | Complexity vs near-zero memory differences; documented limitation | Limitation in notes/README |
| Increase inference measurement iterations to 2,000 | P-003 follow-up | Accepted | Reduce timing noise from short windows | Rerun benchmarks; results recorded |
| Prebuild only one unique cycle of inference batches | A-010 | Accepted | Removes ~32 MB unnecessary prebuilt tensors per strategy | Final peak RSS 419.8 → 420.3 → 420.6 MB; 48 tests pass |
| Load checkpoint once in inference model loader | A-011 | Accepted | Removes redundant file read/allocation | Tests pass; predictions unchanged |

### Accepted Changes

- **A-001 / environment:** Created `.venv` with Python 3.12.13, CPU PyTorch
  2.16.0+cpu, compatible packages; project installed editable.
- **A-002 / normalization:** `data.py` divides by `PIXEL_SCALE = 16.0`; no
  validation/test statistics used.
- **A-003 / accumulation:** `train_one_epoch` accumulates summed-loss gradients
  weighted by batch size and normalizes by group sample count before stepping.
  Tests cover equal batches and partial final batch (`n=30`, micro-batch 8,
  accumulation 4).
- **A-004 / checkpointing:** `save_checkpoint` uses temp file + `os.replace`;
  `load_checkpoint` validates `format_version` and required fields. Checkpoint
  restoration verified identical to in-memory model predictions
  (`checkpoint_restore_max_abs_diff = 0.0`, `checkpoint_predictions_identical = true`).
- **P-003 / inference benchmark stability:** Configs updated to warm-up 50,
  measurement 2,000 calls, 5 repetitions; final measured results recorded below.
- **A-010 / inference batch prebuild cycle:** `_build_cycle_batches` now
  prebuilds only `N / gcd(N, batch_size)` unique batch tensors; measured
  inference process peak RSS stayed within 0.8 MB across strategies in the
  final run.
- **A-011 / single-read checkpoint loading:** `load_model_from_checkpoint`
  reads the checkpoint once and loads model weights directly from the payload;
  covered by checkpoint/inference tests.

### Rejected Changes

- **Pandas export (A-008):** Rejected to keep runtime dependencies minimal.
  Implemented JSON/CSV export with standard library; tested roundtrip and nested
  dict flattening.
- **Subprocess-per-experiment memory isolation (A-009):** Deferred. CPU memory
  remains process peak RSS with an explicit limitation; GPU memory would use
  CUDA counters when available.

---

## 6. Benchmark Results — Before and After Optimization

All values in this section were produced by the executed commands on
2026-12-25 and are stored in `results/` (`training_benchmark.json/csv`,
`inference_benchmark.json/csv`, `report.md`). No values are manual estimates.

### 6.1 Environment Information

| Field | Actual Value |
|---|---|
| Operating system | Linux-6.8.0-149-generic-x86_64-with-glibc2.35 |
| Python version | 3.12.13 |
| PyTorch version | 2.16.0+cpu |
| NumPy version | 2.5.5 |
| Scikit-learn version | 1.10.0 |
| CPU model | 12th Gen Intel(R) Core(TM) i5-1240P |
| GPU model | None (CUDA unavailable) |
| Execution device | cpu |
| RAM | 15.29 GiB |
| Random seed | 42 |
| PyTorch thread count | 1 |

### 6.2 Training Performance

Baseline = `standard_bs64` (standard training, batch 64, accumulation 1,
effective batch 64). Optimized = `standard_bs128` (larger batch, effective 128)
from the executed gradient-accumulation experiment suite. Both run 20 epochs,
Adam lr 0.001, 3 repeats, seed 42.

| Metric | Baseline (`standard_bs64`) | Optimized (`standard_bs128`) | Difference |
|---|---:|---:|---:|
| Training duration (seconds, full fit) | 0.4825 ± 0.0071 | 0.3498 ± 0.0221 | −0.1327 s (−27.5%) |
| Training-only duration (seconds) | 0.4315 | 0.2994 | −0.1321 s |
| Throughput (samples/sec, training only) | 53,270.9 ± 1,081.9 | 76,937.1 ± 4,591.3 | +23,666.2 (+44.4%) |
| Validation accuracy (%) | 96.88 ± 0.00 | 95.49 ± 0.00 | −1.39 percentage points |
| Peak memory (MB, process peak RSS) | 417.7 ± 0.0 | 417.7 ± 0.0 | 0.0 MB (not isolated) |

**Experiment configuration:**

- Dataset: Digits; 1,149 train / 288 validation / 360 test samples
- Model architecture: MLP 64 → 128 → 64 → 10 (17,226 parameters), ReLU, no dropout
- Optimizer: Adam
- Learning rate: 0.001; weight decay 0.0
- Epoch count: 20
- Batch size: 64 (baseline) vs 128 (optimized)
- Effective batch size: 64 vs 128
- Gradient accumulation steps: 1 vs 1
- Number of repeated runs: 3 each
- Samples processed per epoch: 1,149; total training samples per run: 22,980

**Analysis:**

Increasing batch size from 64 to 128 reduced full-fit wall time by ~27.5% and
increased training-only throughput by ~44.4% on this CPU workload at a fixed
20-epoch budget. Validation accuracy was 1.39 percentage points lower at 20
epochs (95.49% vs 96.88%); the experiment does not control for convergence, so
this is a speed/accuracy trade-off rather than a strict optimization win. CPU
peak RSS was effectively flat and is a process-lifetime high-water mark, so no
memory conclusion is drawn. The batch-size sweep independently measured
`batch_size_64` at 0.4772 s and 54,143.8 samples/s (small timing variation vs
`standard_bs64`, same configuration measured later in the run).

### 6.3 Inference Performance

Baseline = `batched` (batch 64, `torch.no_grad()`). Optimized =
`optimized_batched` (batch 64, `torch.inference_mode()`). Single-sample strategy
is reported separately below. Configuration: reference checkpoint
`results/checkpoints/experiment_model.pt`, test split 360 samples, device CPU,
50 warm-up calls, 2,000 timed calls per repetition, 5 repetitions.

| Metric (per-sample unless noted) | Baseline (`batched`) | Optimized (`optimized_batched`) | Difference |
|---|---:|---:|---:|
| Mean latency (ms) | 0.00091 | 0.00098 | +0.00007 ms (+7.6% slower) |
| P50 latency (ms) | 0.00083 | 0.00089 | +0.00007 ms (+8.0%) |
| P95 latency (ms) | 0.00145 | 0.00151 | +0.00006 ms (+3.9%) |
| Throughput (samples/sec) | 1,103,852.1 ± 40,175.3 | 1,035,126.5 ± 111,247.7 | −68,725.6 (−6.2%) |
| Memory usage (MB, process peak RSS) | 420.3 | 420.6 | +0.3 MB (not isolated) |
| Per-batch mean / P50 / P95 latency (ms) | 0.0580 / 0.0529 / 0.0928 | 0.0624 / 0.0572 / 0.0964 | — |
| Accuracy (%) | 97.50 | 97.50 | 0 |

Single-sample strategy (Strategy A, batch 1, `torch.no_grad()`):
mean 0.02470 ms, P50 0.02135 ms, P95 0.04677 ms, throughput
40,579.2 ± 2,127.2 samples/s, accuracy 97.50%, process peak RSS 419.8 MB.
Batched throughput was **27.20×** single-sample throughput.

**Experiment configuration:**

- Model checkpoint: `results/checkpoints/experiment_model.pt` (test loss 0.103137)
- Execution device: cpu
- Batch size: 64 (single-sample uses 1)
- Warm-up iterations: 50
- Measurement iterations: 2,000 per repetition
- Number of repetitions: 5
- Inference strategies: `single_sample`, `batched`, `optimized_batched`

**Correctness verification:**

- Prediction consistency: all strategies allclose at `atol=1e-4`, `rtol=1e-4`
- Numerical tolerance: max abs logit diff vs batched baseline: single-sample
  `3.8147e-06`; optimized_batched `0.0`
- Classification accuracy: 97.50% for all strategies on the 360-sample test set
- Any observed differences: predicted classes identical; only tiny floating
  point difference for single-sample execution order

**Analysis:**

Batching produced the dominant measured inference gain: ~27× throughput and
~27× lower per-sample mean latency than single-sample execution on CPU, because
per-call framework/dispatch overhead is amortized across 64 samples. Using
`torch.inference_mode()` instead of `torch.no_grad()` did not improve
performance in this run; measured throughput was ~6% lower and P95 latency ~4%
higher. An earlier shorter run (~200 timed calls) showed both directions of
difference, indicating that the effect is at/below timing noise for this tiny
MLP rather than a demonstrated regression or speedup. No claim of speedup is
made for Strategy C. After the A-010 batch-prebuild fix, process peak RSS was
419.8 → 420.3 → 420.6 MB across sequential strategies instead of growing by
tens of MB; values remain cumulative process high-water marks, not isolated
per-strategy measurements.

### 6.4 Batch Size Comparison

From the executed batch-size sweep (Adam, lr 0.001, 20 epochs, 3 repeats;
1,149 train samples/epoch; 22,980 training samples per run).

| Batch Size | Training Time (s) | Throughput (samples/s) | Validation Accuracy (%) | Memory (MB, peak RSS) |
|---:|---:|---:|---:|---:|
| 16 | 1.3829 ± 0.0061 | 17,619.0 ± 41.0 | 98.26 | 416.9 |
| 32 | 0.7752 ± 0.0165 | 32,169.6 ± 728.4 | 97.92 | 417.0 |
| 64 | 0.4772 ± 0.0105 | 54,143.8 ± 1,076.8 | 96.88 | 417.4 |
| 128 | 0.3448 ± 0.0148 | 79,122.3 ± 628.9 | 95.49 | 417.7 |

All values come from executed experiments. Validation accuracy decreased
monotonically with batch size at the fixed 20-epoch budget, while throughput and
time improved. Memory values are process peak RSS and nearly constant.

### 6.5 Benchmark Methodology

1. Hardware/software environment recorded in JSON via `get_environment_info`.
2. Warm-up: 50 untimed forward calls for inference; training has no separate
   warm-up beyond first-epoch execution (timed runs include startup of each fit).
3. Measurement iterations: inference 2,000 timed calls per repetition; training
   full 20-epoch fit per repeated run.
4. Repeated experiment count: training 3 repeats per configuration; inference 5
   repetitions per strategy.
5. Timing methodology: `time.perf_counter()`; training `fit` wall time and
   per-epoch train/validation durations; inference per-call forward-pass timing.
6. CPU/GPU synchronization: CUDA synchronized before/after timed calls when on
   CUDA; CPU requires no explicit sync. Recorded results are CPU-only.
7. Memory methodology: CPU `/proc/self/status` VmRSS/VmHWM (process peak RSS,
   not isolated); CUDA allocated/max allocated counters when available (None
   here).
8. Statistical calculations: mean, sample standard deviation (`ddof=1`),
   P50/P95 via `numpy.percentile` linear interpolation, throughput = samples /
   elapsed time.
9. Variability sources: CPU scheduling/frequency, short run windows, process
   ordering for cumulative peak RSS, thread count.

Model-only inference latency is measured with inputs pre-materialized on the
execution device; end-to-end latency including data loading, preprocessing,
host-to-device transfer, batching, and application overhead is not measured.

---

## 7. Tests Personally Verified

### 7.1 Automated Test Results

Executed by the AI agent with `source .venv/bin/activate && python -m pytest -q`:
**54 passed**.

| Test | Expected Behavior | Actual Result | Status |
|---|---|---|---|
| Dataset loading | Valid dataset returned | Shapes/dtypes/finite/[0,1] range verified | Passed (automated) |
| Dataset splitting | Deterministic splits | Deterministic, stratified, disjoint indices covering 1,797 samples | Passed (automated) |
| Model forward pass | Correct output dimensions | Output shapes for batch 1/7/32, config/dropout/init/validation tested | Passed (automated) |
| Training loop | Finite training loss | Finite loss/accuracy, evaluation metrics, config validation, NaN detection | Passed (automated) |
| Gradient accumulation | Correct accumulated gradients | Exact parameter equivalence vs full batch incl. partial final group | Passed (automated) |
| Checkpoint restoration | Equivalent restored predictions | Identical outputs/state/optimizer; RNG restore; malformed checkpoint errors | Passed (automated) |
| Inference consistency | Valid consistent predictions | All strategies match predictions; metrics/latency/throughput validated | Passed (automated) |
| Benchmark metrics | Correct statistical calculations | Known-value latency stats, throughput, accuracy, aggregation, CSV/JSON, plotting pipeline | Passed (automated) |
| Invalid inputs | Appropriate error handling | Typos/shape/dtype/NaN/Inf/empty/invalid config/missing file cases raise | Passed (automated) |

Test files: `tests/test_data.py` (9), `tests/test_model.py` (6),
`tests/test_training.py` (14), `tests/test_checkpoint.py` (6),
`tests/test_inference.py` (10), `tests/test_benchmarking.py` (9). Total: 54.

### 7.2 Developer Verification Checklist

Only mark an item verified after personally inspecting or executing it.
**Status: all unchecked pending developer personal confirmation.** The AI agent
executed the automated suite and CLI commands, but per AGENTS.md an AI agent's
execution is not equivalent to personal developer verification.

- [ ] I verified that dataset preprocessing works.
- [ ] I verified that training completes successfully.
- [ ] I inspected the training and validation loss.
- [ ] I verified model checkpoint saving.
- [ ] I verified checkpoint restoration.
- [ ] I checked prediction consistency across inference strategies.
- [ ] I inspected actual benchmark output.
- [ ] I verified P50 and P95 latency calculations.
- [ ] I verified throughput calculations.
- [ ] I reviewed the benchmark methodology.
- [ ] I reviewed the generated plots.
- [ ] I inspected important pytest cases.
- [ ] I executed the documented CLI commands.
- [ ] I reviewed the final repository structure.

**Important:** An AI agent reporting that a test passed is not equivalent to personal verification.

### 7.3 Verification Evidence

| Verification | Evidence |
|---|---|
| Training execution | `python -m mlopt.cli train --config configs/default.yaml`; 20 epochs logged; final val acc 0.9688; test loss 0.103137, test acc 0.9750; `results/train_metrics.json` |
| Checkpoint recovery | `checkpoint_restore_max_abs_diff = 0.0`, `checkpoint_predictions_identical = true` in `results/train_metrics.json`; checkpoint tests passed |
| Inference benchmark | `results/inference_benchmark.json`, `results/inference_benchmark.csv`, `results/report.md` |
| Unit tests | `54 passed` from `python -m pytest -q` |
| Performance visualization | `results/training_time_by_batch_size.png`, `training_throughput_comparison.png`, `inference_latency_comparison.png`, `inference_throughput_comparison.png`, `memory_usage_comparison.png` |
| CLI functionality | Executed `train`, `benchmark-inference`, `run-experiments`, `plot` successfully (exit 0) |
| Experiment suite | `results/training_benchmark.json/csv`, `results/training_benchmark_raw.csv`, `results/reference_training.json` |

---

## 8. Technical Observations and Learnings

### Training Optimization
- Larger batches (16 → 128) increased measured training throughput from
  17,619.0 to 79,122.3 samples/s and reduced full-fit time from 1.3829 s to
  0.3448 s at 20 epochs.
- Validation accuracy at the fixed 20-epoch budget fell from 98.26% (batch 16)
  to 95.49% (batch 128), showing a throughput/accuracy trade-off when epochs are
  not adjusted.
- Gradient accumulation matched standard training validation accuracy for the
  same effective batch size (96.88% at effective 64; 95.49% at effective 128)
  but was slower: at effective 64, 0.4825 s (standard) vs 0.6374 s (32×2) vs
  0.9381 s (16×4); at effective 128, 0.3498 s (standard) vs 0.4323 s (64×2) vs
  0.5723 s (32×4). Accumulation is not a free speedup on CPU; it adds micro-batch
  overhead.
- Memory (process peak RSS) was ~416.9–417.7 MB across training configs, with
  tiny differences that cannot support memory conclusions.

### Inference Optimization
- Batched inference (batch 64) achieved ~27.2× the throughput of single-sample
  inference (1,103,852.1 vs 40,579.2 samples/s) and ~27× lower per-sample mean
  latency (0.00091 vs 0.02470 ms) on CPU.
- `torch.inference_mode()` vs `torch.no_grad()` showed no measured speedup on
  this tiny MLP: 1,035,126.5 vs 1,103,852.1 samples/s (ratio 0.938) in the final
  run, with earlier shorter runs varying in direction. Timing noise is comparable
  to any effect at sub-millisecond batch latency.
- Model-only latency differs from end-to-end latency: benchmarked inputs were
  pre-materialized on device, so the measurements do not include loading,
  preprocessing, or transfer overhead.

### Numerical Computing
- Single-sample and batched forward passes differed by at most `3.81e-06` in
  logits (floating-point reduction order), well within the `1e-4` tolerance;
  predicted classes and accuracy (97.50%) matched exactly.
- `torch.inference_mode()` batched logits matched `torch.no_grad()` batched
  logits exactly (`max_abs_diff = 0.0`).
- Sample-weighted gradient accumulation tests verified numerical equivalence to
  large-batch updates (parameters `allclose` within `1e-5`/`1e-4` tolerance).
- Non-finite loss/parameter guards are present and tested via NaN injection.

### Benchmarking
- Short timed windows showed substantial variation; increasing inference
  measurements to 2,000 calls × 5 repetitions improved repeatability of
  throughput std but still left sub-millisecond noise.
- Duplicate-equivalent training configurations measured at different points in
  the run differed slightly: `batch_size_64` 0.4772 s vs `standard_bs64`
  0.4825 s (same batch/accum/epochs), consistent with run-order/system noise.
- CPU peak RSS is cumulative in-process. Before the A-010 batch-prebuild fix,
  values grew across sequential inference strategies (419.8 → 453.1 → 485.4 MB).
  After prebuilding only one unique cycle of input batches, the final run
  measured 419.8 → 420.3 → 420.6 MB; values still cannot be interpreted as
  strictly isolated per-strategy memory footprints.
- Hardware-dependent performance: results apply to the recorded CPU-only
  environment with one PyTorch thread and should not be generalized to GPU or
  multi-threaded runs without new measurements.

---

## 9. Known Limitations

| Limitation | Impact | Potential Improvement |
|---|---|---|
| Small Digits dataset (1,797 samples) | Limited scalability conclusions; training runs ~0.3–1.2 s | Benchmark on larger datasets |
| CPU-focused execution (no CUDA available) | No GPU latency/throughput/memory evidence | Run CUDA experiments with synchronization and report separately |
| Simple MLP architecture | Limited model complexity; tiny inference batches at sub-ms scale | Evaluate CNN/larger models where optimization effects are clearer |
| Process peak RSS for CPU memory | Not isolated per configuration; flat/cumulative values | Subprocess-per-experiment memory isolation |
| Model-only latency | Excludes data loading, preprocessing, H2D transfer, batching/queueing | Add end-to-end request latency benchmark |
| Fixed epoch budget for training sweeps | Larger batches reach lower validation accuracy at 20 epochs | Compare at equal validation accuracy or equal convergence time |
| Few repeats (3 training, 5 inference) | Residual timing noise, especially inference_mode comparison | More repeats / longer windows / controlled CPU affinity |
| Single PyTorch thread for benchmarks | Results do not represent multi-thread throughput | Compare thread counts explicitly |
| Resumed training shuffle sequence restarts | Resumed training not bitwise identical to uninterrupted | Persist/restore DataLoader sampler generator state |
| Exact edge cases under mixed precision / GPU accumulation | Not evaluated | Add GPU/mixed-precision accumulation tests |
| Environment-specific pytest plugin workarounds | ROS plugins must remain disabled in this shell | Run tests in clean environment without ROS PYTHONPATH |
| `train_metrics.json` predates final inference config | Embedded `config.inference` snapshot has 20 warm-up / 200 measurement calls, while final benchmarks use 50 / 2,000; training metrics and checkpoint weights remain valid and match the final reference run | Regenerate `train_metrics.json` with the final config for a fresh run if updated metadata is required; left unchanged to preserve original run provenance |

---

## 10. Final Engineering Review

Completed by the AI agent after implementation and execution.

### Implementation Quality
- [x] Modular architecture.
- [x] Correct model implementation.
- [x] Reliable training pipeline.
- [x] Reliable inference pipeline.
- [x] Reproducible experiments.
- [x] Correct checkpoint handling.

### Performance Quality
- [x] Meaningful baseline.
- [x] Actual benchmark measurements.
- [x] Valid latency calculations.
- [x] Valid throughput calculations.
- [x] Memory measurements where supported (CPU peak RSS; GPU N/A).
- [x] Optimization trade-offs documented.

### Software Quality
- [x] Automated tests pass (54 passed).
- [x] Error handling implemented.
- [x] Type hints and docstrings.
- [x] Dependencies documented.
- [x] CLI commands verified (AI-agent execution; developer personal verification pending).

### Documentation Quality
- [x] README completed.
- [x] Architecture documented.
- [x] Methodology documented.
- [x] Engineering notes updated.
- [x] Known limitations documented.

### Final Assessment

**Implementation status:** Complete (agent-verified; developer review pending)

**Automated test status:** 54 passed on CPU via `python -m pytest -q`

**Benchmark status:** Completed with real measurements; results recorded in
section 6 and `results/`

**Documentation status:** Complete (agent-authored; developer personal
verification pending in 7.2)

**Outstanding issues:**

- Developer has not yet personally verified the checklist in 7.2.
- No CUDA device was available; GPU benchmarks and GPU memory measurements are
  not performed.
- CPU peak memory is not isolated per configuration.
- Resumed training after checkpoint load does not preserve the exact shuffle
  generator sequence of the original run.
- `torch.inference_mode()` did not demonstrate a speedup over `torch.no_grad()`
  for this tiny model; no speedup is claimed.
- `results/train_metrics.json` retains its original embedded inference config
  snapshot (20 warm-up / 200 timed calls) because it predates the final
  50 / 2,000 benchmark configuration; training metrics and checkpoint weights
  remain valid and match the final reference run.

**Final engineering observations:**

Implemented a complete, configuration-driven PyTorch training/inference lab
with deterministic data splits, strict input validation, sample-weighted
gradient accumulation, atomic full-state checkpoints with restoration checks,
three inference strategies with prediction-consistency validation, a reusable
benchmarking framework exporting JSON/CSV and reports, five plots sourced only
from measured results, and 54 passing automated tests.

Measured on a CPU-only 12th Gen Intel i5-1240P with one PyTorch thread: larger
training batches substantially improved throughput (17,619.0 → 79,122.3
samples/s) with lower validation accuracy at fixed epochs; gradient accumulation
matched effective-batch accuracy but was slower than standard large-batch
training; batched inference achieved ~27.2× single-sample throughput; and
`inference_mode` showed no reliable speedup at this scale. Checkpoints restored
identical predictions, and all inference strategies agreed on predictions and
97.50% test accuracy. Results are explicitly hardware- and configuration-bound.

---

## Documentation Integrity Rules

1. Never fabricate problems, agent suggestions, or development history.
2. Never invent benchmark numbers.
3. Never mark unexecuted tests as passed.
4. Never claim personal verification without developer confirmation.
5. Preserve rejected suggestions because they demonstrate engineering judgment.
6. Include enough technical detail to reproduce important experiments.
7. Update this document throughout development rather than filling it entirely at the end.

**The purpose of this document is to demonstrate engineering ownership, critical thinking, debugging ability, and evidence-based optimization.**
