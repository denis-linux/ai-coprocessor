# 004. Adaptive allocation of computational resources

## User observations
Forecasting experiment on Xeon and RTX 3050:
| Configuration | Iteration time |
|---|---:|
| CPU, 36 threads | 1.100 s |
| RTX 3050 | 0.200 s |
| CPU, 4 threads | 0.117 s |

GPU utilization approximately 7%. According to the user, profiling revealed memory copying, data comparisons, synchronization and model saving. Training stages, engines and checkpoint frequencies differed: these figures are not a controlled comparison and do not establish language-model speedups.

## Hypotheses
- Tune thread count for each operation instead of using every core.
- Small operations may favor CPU, large matrix operations GPU; account for transfers.
- Reuse buffers, minimize copying, account for cache, AVX2/FMA, NUMA, SMT, synchronization and checkpointing.
- Parallelize independent tasks: e.g., nine executors with four logical CPUs each on a 36-thread Xeon. Hypothesis, not a measured result; account for physical cores and memory contention.

## Architecture
Large LLM → task dispatcher (executor selection) → specialized tools → resource dispatcher (threads, SIMD, memory, CPU/GPU) → hardware. Background learning must not disrupt inference latency.

## Experiment
Same weights, data, precision, engine and checkpoint frequency. Threads 1/2/4/8/12/18/36 within available CPUs; GPU if supported. Warm-up, repeated measurements, median and p95. Measure loading, prefill, decode, training and saving separately. Then test parallel independent tasks, aggregate throughput and latency. Use perf, taskset, numactl, nvidia-smi; energy when counters are available. Optimize cost per correct task, not just iteration time.

Status: observations from a related user experiment and language-model validation plan.
