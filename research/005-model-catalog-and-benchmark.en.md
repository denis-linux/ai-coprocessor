# 005. Ready-made model catalog and automated benchmark

Goal: reuse existing implementations, test each architecture on its assigned role, avoid training everything from scratch.

| Architecture | Candidate | Training | Test |
|---|---|---|---|
| N-gram | [KenLM](https://github.com/kpu/kenlm) | Corpus; not online out of the box | Next command |
| PPM | [PyPPMd](https://github.com/miurahr/pyppmd) | Adaptive | Compression; prediction needs separate interface |
| CTW | [Implementations](https://github.com/topics/context-tree-weighting) | Adaptive | Event probability |
| PAQ | [PAQ8PX](https://github.com/hxim/paq8px) | Adaptive | Lossless compression |
| Weightless NN | [WiSARD](https://github.com/IAZero/wisardpkg) | Own data | Error classification |
| Reservoir | [ReservoirPy](https://github.com/reservoirpy/reservoirpy) | Readout | Anomalies |
| NGRC | [Authors' code](https://github.com/quantinfo/ng-rc-paper-code) | Data | Time series |
| FNO | [NeuralOperator](https://github.com/neuraloperator/neuraloperator) | Physical task | Simulation |
| LSTM | [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) | Usually required | Events |
| RWKV | [RWKV-7 0.4B](https://huggingface.co/fla-hub/rwkv7-0.4B-world) | Weight candidate | Answers |
| Mamba | [130M](https://huggingface.co/state-spaces/mamba-130m) | Base weights | Sequences |
| Hymba | [1.5B Instruct](https://huggingface.co/nvidia/Hymba-1.5B-Instruct) | Weights | Function calling |
| Transformer | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Weights | Control model |

Links are discussion candidates; verify availability, licenses, exact revisions and CPU runtime. Base weights do not guarantee instruction following. Weight-only FP16/INT4 sizes: Mamba 260/65 MB, RWKV 800/200 MB, Qwen approximately 980/245 MB, Hymba 3000/750 MB; INT4 theoretical, not guaranteed format availability.

## Benchmark
Hardware Detection → Model Downloader → Model Runner → Functional Benchmark → CPU Autotuning → Parallel Benchmark → Report Generator (JSON/CSV/HTML). Isolate dependencies, pin versions and hashes, check download errors, retain reports and disclose skips. CPU-first; optional GPU. Apply research 004 methodology.

Proposed structure: install.sh, run.sh, benchmark.sh, engines/ (13 adapters), datasets/, scheduler/, models/, results/. Target interface: `bash benchmark.sh --all --auto-tune` (not implemented).

First stage: N-gram, Reservoir, Mamba 130M, RWKV 400M, Qwen 500M. Hymba after CPU compatibility checks. For each role compare against a simple algorithm and suitable reference; do not compare incompatible metrics across tasks. Add Plasticity Benchmark from research 003.

Status: plan; models not downloaded, scripts not created, tests not executed.
