# Methodology for optimizing artificial intelligence computation

## 1. Purpose of this document

Use practical optimization experience from the Forecaster project when developing subsequent AI systems.

Avoid repeating previous mistakes. Design computational architecture with processor, RAM, storage, parallelism and continual learning mechanisms in mind.

## 2. Initial experimental conditions

Hardware:

- Intel Xeon, 36 logical processors.
- AVX, AVX2, FMA support.
- Approximately 60 GiB RAM.
- NVIDIA RTX 3050, 8 GB VRAM.
- SATA SSD.
- NVMe SSD.
- Linux operating system.

CatBoost with continual fine-tuning was used as the experimental engine.

Initially the system was slow despite substantial idle computational resources.

Sequential profiling and optimization substantially accelerated training cycles without changing the mathematical algorithm.

## 3. Mistake 1. Assuming GPU is always faster than CPU

### What we overlooked

We assumed moving computation to GPU would automatically accelerate training.

We did not account for:

- Workload size.
- GPU overhead.
- Transfers between RAM and VRAM.
- Computational batch size.
- Engine-specific implementation details.
- GPU support for continual learning.

### What we found

GPU utilization was inefficient. Compute-unit utilization was often below 10%.

CatBoost did not support our continuation mechanism via init_model on GPU.

An alternative XGBoost GPU experiment also showed no clear advantage for the selected training mode.

### How we solved it

We returned to CPU and continued optimizing the existing computational process.

### Rule

Do not choose GPU or CPU in advance.

First compare on identical data, comparable models and the same computational task.

## 4. Mistake 2. Using the maximum number of threads

### What we overlooked

We assumed 36 computational threads would be more efficient than four.

We did not account for:

- Thread synchronization.
- CPU cache contention.
- RAM bandwidth.
- Operating system thread scheduling.
- Sequential algorithm sections.
- Parallelization overhead.

### What we found

In one experiment, 36 threads resulted in approximately 1.1 seconds per iteration.

After switching to four threads and reducing model-save frequency, individual iterations fell to approximately 0.12 seconds.

The effects of these two optimizations were not measured separately, so the entire speedup cannot be attributed solely to fewer threads.

### How we solved it

We limited thread count and reduced unnecessary writes.

### Rule

Experimentally determine the optimal thread count for every computational engine.

Test:

- 1 thread.
- 2 threads.
- 4 threads.
- 8 threads.
- 16 threads.
- Maximum available threads.

Do not treat maximum CPU utilization as a goal in itself. The main metric is the rate of useful work.

## 5. Mistake 3. Optimizing computation without identifying the bottleneck

### What we overlooked

With low CPU utilization, we assumed the mathematical algorithm itself was the problem.

### What we found

Profiling showed that the processor spent a substantial amount of time waiting for I/O completion rather than computing.

The Linux kernel stack contained:

- rq_qos_wait
- wbt_wait
- blk_mq_submit_bio
- ext4_writepages
- filemap_flush
- ext4_rename

The process was in state D — uninterruptible sleep.

### How we solved it

We began examining the entire computational pipeline, including the operating system kernel and storage.

### Rule

Before optimizing the mathematical algorithm, determine exactly where time is lost.

Use:

- top -H
- htop
- perf stat
- perf record
- perf report
- iostat
- pidstat
- nvidia-smi
- /proc/PID/stack
- /proc/PID/status

Do not change the algorithm before identifying the actual bottleneck.

## 6. Mistake 4. Inefficient storage use

### What we overlooked

The model was continually saved to a SATA SSD.

As the model grew, so did the volume of written data.

### What we found

Saving operations substantially limited cycle performance.

Training and saving took approximately 14 seconds.

### How we solved it

We moved the project to an NVMe SSD.

Training and saving dropped to approximately 3.9 seconds at one experimental stage.

Approximate speedup: 3.6×.

### Rule

Account for storage speed and latency when designing computational systems.

Before purchasing faster storage, however, check whether writes can be removed entirely from the critical path.

## 7. Mistake 5. Saving the model after every iteration

### What we overlooked

After every training cycle the entire model was serialized and written to storage.

The model was already in RAM and could be used for the next cycle without saving again.

### What we found

Model size reached approximately 593 MiB.

When results improved, the program:

1. Saved the current model.
2. Created an additional copy of the best model.
3. Updated the checkpoint.
4. Deleted the previous version.

Consequently, a single successful cycle could write more than 1 GiB.

Even NVMe became a bottleneck.

Profiling showed:

- NVMe utilization in one interval: 99.2%.
- Write latency: 142–162 ms.
- CPU usage: approximately one logical processor out of 36 on average.
- Most computational resources were idle.

### How we solved it

We completely removed large-file saving from the main training loop.

We switched to a RAM-only architecture.

The model is saved only on graceful process termination, reaching a specified cycle count, or triggering the available-memory safeguard.

### Rule

Do not save large intermediate states without practical necessity.

Use RAM to store:

- Current model.
- Best model.
- Dataset.
- Intermediate computations.
- Temporary data structures.
- Results of previous iterations.

Write only what genuinely needs to persist.

## 8. Mistake 6. Duplicating large files

### What we overlooked

The best model was created by fully copying the current model file.

This caused additional reads and writes of hundreds of megabytes.

### How we solved it

The best model is now stored in RAM.

At final saving, if the current and best models match, use a hard link instead of physically copying the file.

If the models differ, save both versions.

### Rule

Avoid physically copying large objects when any of the following is sufficient:

- Object reference.
- Pointer.
- Hard link.
- View of an existing data array.
- Copy-on-write.
- Reuse of an allocated buffer.

Verify that the chosen mechanism does not inadvertently modify previously saved state.

## 9. Mistake 7. Underutilizing RAM

### What we overlooked

Despite approximately 60 GiB of RAM, the program architecture was oriented around continual storage writes.

### How we solved it

We moved the working loop into RAM.

Current architecture:

1. Load the model from storage once.
2. Load and prepare the dataset once.
3. Train.
4. Run the benchmark.
5. Update the current model in RAM.
6. Update the best model in RAM if necessary.
7. Write a small amount of textual statistics.
8. Repeat computation.
9. Save the model to storage on completion.

After optimization, training alone takes approximately 1.6 seconds and benchmarking 0.17 seconds.

Approximately 57 GiB RAM remains available.

### Rule

If RAM is sufficient, design computational architecture around it.

Do not use storage as intermediate storage where RAM is sufficient.

Provide protection against memory exhaustion. The current implementation checks an 8 GiB available-RAM threshold between cycles.

Use periodic checkpoints when necessary to protect against crashes. Saving frequency should be determined by acceptable progress loss, not iteration count.

## 10. Mistake 8. Unnecessary data movement inside computation

### What we found

CPU profiling showed the following shares of processor cycles:

- memcmp AVX2 — 13.51%.
- UpdateWeighted — 10.84%.
- CalcTreesBlocked — 9.66%.
- memmove AVX — 8.07%.
- rep_movs — 3.58%.
- clear_page — 3.45%.

Memory comparison and movement via memcmp and memmove alone accounted for 21.58% of recorded processor cycles.

### Conclusion

A substantial share of computational resources is spent on auxiliary operations rather than training itself.

AVX and AVX2 are already used by system libraries. This alone does not establish effective vectorization of the mathematical algorithm.

### Rule

When developing custom computational engines:

- Minimize memcpy, memmove and memcmp.
- Reuse allocated buffers.
- Avoid unnecessary allocations.
- Use contiguous data layouts.
- Account for L1, L2 and L3 cache sizes.
- Investigate SIMD vectorization of mathematical operations.
- Reduce data format conversions.
- Verify the necessity of every intermediate object.

These directions still require separate experiments.

## 11. Mistake 9. Numerous small computational requests

### What we found

A 100-question benchmark is executed through 100 separate model calls.

Every call introduces additional overhead.

### Possible solution

Use batch processing.

Measure separately:

- Single-request latency.
- Batch throughput.
- Data preparation time.
- Actual computation time.

### Rule

Combine independent computations if doing so reduces overhead.

Do not confuse lower average cost per request in a batch with lower single-request latency.

This optimization has not yet been implemented.

## 12. Mistake 10. Failure to measure stages separately

### What we overlooked

The original training_seconds metric included both training and model saving.

This made it impossible to identify the slow stage precisely.

### How we solved it

We added separate metrics:

- fit_seconds — training itself.
- benchmark_seconds — quality evaluation.
- available_ram_gib — available RAM.
- save_seconds — final saving.
- delta_mae — change in error.

### Rule

Every stage of the computational pipeline must have its own timing metric.

Do not combine computation, data preparation, serialization and I/O in a single metric.

## 13. Mistake 11. Failure to evaluate long-term learning efficiency

### What we found

Tree count increased from 7,710 to 20,710.

WAPE decreased from 10.20% to 6.52%.

However, subsequent training cycles gradually yielded smaller quality gains.

The model continued growing.

### Rule

When selecting AI architectures, consider:

- Long-term learnability.
- Preservation of plasticity.
- Catastrophic forgetting.
- Model size growth.
- Quality gain per unit of computation.
- Ability to remove redundant parameters.
- Ability to acquire new skills.
- Ability to retain previously acquired skills.

Do not equate unlimited parameter addition with unlimited intelligence development.

Investigate Continual Learning, Lifelong Learning, Continual Backpropagation, Dynamic Neural Networks and Loss of Plasticity.

Always evaluate quality on previously unseen data. The current Forecaster experiment shows reduced error on familiar data, but does not establish a corresponding improvement in generalization.

## 14. Final optimization results

| Stage | Observed time |
|---|---:|
| Initial SATA SSD implementation | Approximately 14 s |
| Migration to NVMe SSD | Approximately 3.9–5.6 s |
| Training in RAM | Approximately 1.6 s |
| Benchmark in RAM | Approximately 0.17 s |
| Training and benchmark in RAM | Approximately 1.8 s |

Approximate speedup: 7–8×.

The mathematical training algorithm was unchanged.

The comparison is preliminary because model sizes and measured operations differed. Strict confirmation requires a controlled experiment on the same model.

## 15. Mandatory methodology for future systems

When developing any new computational engine, follow this sequence:

1. Define the desired end result.
2. Divide the task into computational stages.
3. Identify dependencies between stages.
4. Find independent operations.
5. Determine optimal data placement.
6. Eliminate unnecessary computation.
7. Eliminate unnecessary data movement.
8. Eliminate unnecessary writes.
9. Make maximum use of available RAM.
10. Experimentally select CPU or GPU.
11. Experimentally select thread count.
12. Measure performance of every stage.
13. Identify the actual bottleneck.
14. Remove the bottleneck.
15. Repeat measurements.
16. Verify result correctness.
17. Save acquired knowledge in technical memory.
18. Repeat the process when a new bottleneck appears.

## 16. Main principle

The most efficient operation is the one that does not need to be performed.

Follow this optimization priority:

1. Remove unnecessary operations.
2. Reuse existing results.
3. Eliminate data movement.
4. Eliminate waiting for external devices.
5. Combine independent operations.
6. Parallelize computation.
7. Vectorize computation.
8. Optimize the mathematical algorithm.
9. Increase hardware resources if necessary.

Do not start optimization by purchasing hardware, increasing thread count or rewriting the mathematical algorithm.

First check whether the system is performing work that does not need to be performed at all.
