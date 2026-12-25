# Benchmark and Experiment Methodology

This document describes how datasets, training, checkpoints, inference, and
benchmarks are constructed and measured. All reported values must come from
executed runs; the README and `engineering-notes.md` contain results from
actual runs on the recorded environment.

## 1. Environment

Every experiment records environment metadata via
`mlopt.reproducibility.get_environment_info`:

- UTC timestamp
- OS/platform, Python version
- PyTorch, NumPy, and Scikit-learn versions
- CUDA availability and GPU model(s) (if any)
- CPU model, logical CPU count, total RAM
- Execution device and `torch.get_num_threads()`

The recorded results were produced on a CPU-only Linux machine with a
12th Gen Intel Core i5-1240P, 15.29 GiB RAM, Python 3.12.13, and PyTorch
2.16.0+cpu, with `num_threads: 1` and seed `42`.

## 2. Data Preparation and Leakage Prevention

- Dataset: Scikit-learn `load_digits()`, 1,797 samples, 64 features (8×8),
  10 classes.
- Normalization: pixel values divided by the known constant `16.0` to scale
  into `[0, 1]`. No statistics are fitted on validation or test data.
- Splitting: deterministic, stratified (`train_test_split` with fixed random
  state and `stratify=y`). The test split is 20% of all data; the validation
  split is 20% of the remaining train+validation data. Result: 1,149 train,
  288 validation, 360 test samples. Split indices are stored and tested for
  disjointness.
- DataLoaders: configurable batch size and worker count; the training loader is
  shuffled with a seeded `torch.Generator`; validation and test loaders are not
  shuffled.
- Model selection and early stopping use the validation split; the test split is
  used only for final evaluation and inference benchmarking.

## 3. Model

- Configurable MLP: input 64, hidden layers `[128, 64]` by default, ReLU
  activations, optional dropout, output 10 classes.
- Hidden Linear layers: Kaiming-normal initialization (`fan_in`, ReLU);
  output Linear layer: Xavier-uniform; biases zero-initialized.
- Model architecture is isolated in `mlopt.model`; training logic is in
  `mlopt.training`.

## 4. Training Engine and Gradient Accumulation

- Loss: cross-entropy; optimizer: Adam (default) or plain SGD; configurable
  learning rate, weight decay, batch size, epochs, and accumulation steps.
- Each batch is validated for float32 features of shape `(N, 64)`, int64 labels
  of shape `(N,)`, finite values, and label range.
- Training loss is checked for NaN/Inf every batch; all parameters are checked
  after each epoch; validation loss is checked during evaluation.
- Structured logging reports per-epoch train loss/accuracy, validation
  loss/accuracy, and epoch time.
- **Gradient accumulation:** micro-batches contribute summed-loss gradients
  (`loss * batch_size`), and the accumulated gradient is divided by the number
  of samples in the accumulation group before `optimizer.step()`. This is
  equivalent to a single large batch with the same effective batch size, even
  for a partial final group. Unit tests compare parameter updates against a
  full-batch run for equal batch sizes and a partial final group.
- Timing:
  - `training_time_s`: wall-clock time for the complete `fit` call (all epochs,
    training + validation + loop overhead).
  - `train_only_time_s`: sum of per-epoch training-loop durations.
  - `validation_time_s`: sum of per-epoch validation durations.
  - `throughput_samples_per_sec = (samples_per_epoch * epochs) /
    train_only_time_s`.
  - Peak memory is recorded per run from device memory counters (`/proc/self`
    RSS for CPU, CUDA peak allocated memory when on CUDA).

## 5. Checkpointing and Resumption

- `save_checkpoint` stores format version, UTC save timestamp, epoch count,
  model state, optimizer state, metrics, config, history, extra metadata, and
  Python/NumPy/PyTorch RNG states. Writes are atomic (`*.tmp` then `os.replace`).
- `load_checkpoint` validates format and restores model/optimizer state,
  optionally restoring RNG states. Errors are surfaced as `CheckpointError`.
- The training pipeline verifies checkpoint restoration by comparing predictions
  from the in-memory model and the reloaded model on the test set (max absolute
  logit difference and prediction equality).
- Resumption restores saved model/optimizer/epoch/history state. Because a new
  DataLoader is created with the configured seed, its shuffle generator restarts;
  resumed training is not guaranteed to be bitwise identical to uninterrupted
  training.

## 6. Inference Strategies

- Inputs are pre-materialized on the execution device before timing; reported
  latency is **model-only forward-pass latency** and excludes data loading,
  preprocessing, host-to-device transfer, batching/queueing, and application
  I/O.
- **Strategy A — `single_sample`:** one sample per forward call under
  `torch.no_grad()`.
- **Strategy B — `batched`:** batches of `inference.batch_size` samples under
  `torch.no_grad()`.
- **Strategy C — `optimized_batched`:** same batching as B under
  `torch.inference_mode()`.
- Timed batches are pre-built by cycling through the test split so every timed
  step has exactly the configured batch size; this isolates forward-pass cost
  and avoids last-batch size noise.
- Warm-up: `warmup_iterations` untimed forward calls run before measurement.
- Measurement: each repetition performs `measurement_iterations` timed calls
  (one sample per call for A; one full batch per call for B/C), repeated
  `repetitions` times.
- Timing: `time.perf_counter()` around each forward call. On CUDA, operations
  are synchronized before and after each timed call. On CPU no explicit sync is
  needed.
- Per-call latencies are collected into a list. For batched strategies, per-sample
  latency is derived by dividing each batch latency by the effective batch size
  (linear scaling of percentiles, not a sum of independent per-sample timings).
  Single-sample latencies are directly per-sample.
- Throughput per repetition is `samples_per_repetition / measured_time`; the
  reported throughput is the mean across repetitions with sample standard
  deviation.
- Correctness: full-test-set logits are computed for each strategy in eval mode
  and compared to the batched baseline (`torch.allclose` with `atol=1e-4`,
  `rtol=1e-4`); predicted classes must match. Accuracy on the test split is
  recorded per strategy. Benchmark execution raises if logits fail the tolerance.

## 7. Statistics

- Mean and sample standard deviation (`ddof=1`; zero for a single value).
- P50 and P95 computed with `numpy.percentile` using linear interpolation.
- Min, max, and latency sample count are also recorded.
- Repeated training configurations are aggregated by name: mean and sample
  standard deviation across repeated runs for numeric fields.

## 8. Memory Measurement

- CPU: current RSS and peak RSS (VmRSS/VmHWM from `/proc/self/status`, falling
  back to `resource.getrusage`). Peak RSS is a process-lifetime high-water mark,
  so values are not isolated per configuration and tend to be flat for this
  small workload.
- CUDA: `torch.cuda.memory_allocated` and `torch.cuda.max_memory_allocated` in
  MiB after resetting peak statistics at experiment start; recorded as `None`
  when CUDA is unavailable.
- No fabricated or estimated memory values are substituted when measurement is
  unsupported (`None` is reported).

## 9. Experiment Configurations

- Batch-size sweep: batch sizes 16, 32, 64, 128 with Adam, lr `0.001`,
  20 epochs, 3 repeats, seed 42.
- Gradient accumulation: effective batch sizes 64 (`64×1`, `32×2`, `16×4`) and
  128 (`128×1`, `64×2`, `32×4`), otherwise the same training configuration,
  3 repeats each.
- Reference model for inference benchmarking: same model/data configuration,
  batch 64, 20 epochs, checkpoint saved at
  `results/checkpoints/experiment_model.pt`.
- Inference benchmark: batch 64, 50 warm-up calls, 2,000 timed calls per
  repetition, 5 repetitions, 360-sample test split.

## 10. Sources of Variability and Reproducibility Limits

- CPU frequency scaling, OS scheduling, background processes, BLAS/MKL thread
  behavior, and hardware differences affect timings.
- Very short training runs (sub-second to ~1.2 s per configuration) and
  sub-millisecond batched forward passes are sensitive to timing noise; repeated
  measurements and mean ± std / percentiles are reported rather than single
  timings.
- Bitwise determinism is requested but not guaranteed across different hardware,
  PyTorch/BLAS versions, or thread counts; deterministic CPU results are
  reported with a fixed thread count.
- GPU measurements require CUDA synchronization and are reported separately
  when a CUDA device is available; no GPU results are claimed here.
- Training optimization experiments compare fixed epoch budgets, not
  equal-accuracy or equal-convergence budgets.
