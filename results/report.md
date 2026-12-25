# Benchmark Comparison Report

## Environment

| Field | Value |
|---|---|
| timestamp_utc | 2026-12-25T05:15:45.057754+00:00 |
| os | Linux-6.8.0-149-generic-x86_64-with-glibc2.35 |
| python_version | 3.12.13 |
| torch_version | 2.16.0+cpu |
| numpy_version | 2.5.5 |
| scikit_learn_version | 1.10.0 |
| cpu_model | 12th Gen Intel(R) Core(TM) i5-1240P |
| cpu_count_logical | 16 |
| ram_total_gib | 15.2900 |
| gpu_models | [] |
| cuda_available | false |
| execution_device | cpu |
| torch_num_threads | 1 |

## Training Benchmarks

| Configuration | Batch | Accum | Eff. batch | Repeats | Time (s) | Throughput (samples/s) | Val accuracy (%) | CPU peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| batch_size_16 | 16 | 1 | 16 | 3 | 1.3829 ± 0.0061 | 17619.0 ± 41.0 | 98.26 ± 0.00 | 416.9 |
| batch_size_32 | 32 | 1 | 32 | 3 | 0.7752 ± 0.0165 | 32169.6 ± 728.4 | 97.92 ± 0.00 | 417.0 |
| batch_size_64 | 64 | 1 | 64 | 3 | 0.4772 ± 0.0105 | 54143.8 ± 1076.8 | 96.88 ± 0.00 | 417.4 |
| batch_size_128 | 128 | 1 | 128 | 3 | 0.3448 ± 0.0148 | 79122.3 ± 628.9 | 95.49 ± 0.00 | 417.7 |
| standard_bs64 | 64 | 1 | 64 | 3 | 0.4825 ± 0.0071 | 53270.9 ± 1081.9 | 96.88 ± 0.00 | 417.7 |
| accum_bs32_x2_eff64 | 32 | 2 | 64 | 3 | 0.6374 ± 0.0049 | 39901.6 ± 551.2 | 96.88 ± 0.00 | 417.7 |
| accum_bs16_x4_eff64 | 16 | 4 | 64 | 3 | 0.9381 ± 0.0209 | 26910.3 ± 708.9 | 96.88 ± 0.00 | 417.7 |
| standard_bs128 | 128 | 1 | 128 | 3 | 0.3498 ± 0.0221 | 76937.1 ± 4591.3 | 95.49 ± 0.00 | 417.7 |
| accum_bs64_x2_eff128 | 64 | 2 | 128 | 3 | 0.4323 ± 0.0106 | 60763.9 ± 1613.7 | 95.49 ± 0.00 | 417.7 |
| accum_bs32_x4_eff128 | 32 | 4 | 128 | 3 | 0.5723 ± 0.0069 | 44822.4 ± 864.5 | 95.49 ± 0.00 | 417.7 |

Training time is wall-clock time for the full fit loop (training + validation). Throughput is computed over training-only epoch time. CPU peak RSS is the process high-water mark and is not isolated per configuration.

## Reference Model (Inference Source)

- Checkpoint: `results/checkpoints/experiment_model.pt`
- Test loss: 0.103137
- Test accuracy: 97.50%

## Inference Benchmarks

| Strategy | Batch | Mean latency (ms) | P50 (ms) | P95 (ms) | Throughput (samples/s) | Accuracy (%) | Consistent |
|---|---:|---:|---:|---:|---:|---:|---|
| single_sample | 1 | 0.0247 | 0.0214 | 0.0468 | 40579.2 ± 2127.2 | 97.50 | True |
| batched | 64 | 0.0009 | 0.0008 | 0.0015 | 1103852.1 ± 40175.3 | 97.50 | True |
| optimized_batched | 64 | 0.0010 | 0.0009 | 0.0015 | 1035126.5 ± 111247.7 | 97.50 | True |

Latency values in this table are normalized per sample. Per-batch latency values are stored in `inference_benchmark.json`. Inputs are pre-materialized on the execution device; these measurements are model-only forward-pass latency.

## Derived Comparisons

| Comparison | Value |
|---|---:|
| batched_vs_single_throughput_ratio | 27.2024 |
| optimized_vs_batched_throughput_ratio | 0.9377 |
| optimized_vs_batched_p95_latency_ratio | 1.0389 |

## Prediction Consistency

| Strategy | Reference | Allclose | Predictions equal | Max abs logit diff |
|---|---|---|---|---:|
| single_sample | batched | True | True | 0.00000381 |
| batched | batched | True | True | 0.00000000 |
| optimized_batched | batched | True | True | 0.00000000 |

## Configuration Highlights

- epochs: 20
- optimizer: adam
- learning rate: 0.001
- model hidden dims: [128, 64]
- seed: 42
