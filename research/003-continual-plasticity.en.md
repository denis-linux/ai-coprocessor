# 003. Continual AI development and preservation of plasticity

## Objective
Find architectures that acquire new abilities without full retraining, retain old skills and control computational costs. Parameter growth alone is not intelligence growth.

## Observation
In the user's CatBoost experiment, tree count increased from 7,710 to 13,810 while error reduction slowed. Evaluation used familiar data; this does not establish loss of plasticity. New tasks and held-out data are required.

## Directions
Continual/Lifelong Learning, Loss of Plasticity, Open-ended Learning; dynamic expansion, renewal of underused neurons, forgetting prevention, transfer to Transformer, RWKV, Mamba, LSTM, open implementations and CPU.

| Method | Principle | Parameter growth |
|---|---|---|
| Experience Replay | Revisit old examples | No, but buffer grows or is bounded |
| EWC | Protect important weights | No |
| Progressive Neural Networks | New blocks, frozen old blocks | Yes |
| Dynamically Expandable Networks | Expand as needed | Yes |
| Shrink and Perturb | Shrink and perturb weights | No |
| ReDo | Renew dormant neurons | No |
| O-LoRA | Separate adaptation subspaces | Adapters |
| Continual Backpropagation | Reinitialize low-utility neurons | No |
| Titans | Trainable memory | Not necessarily |
| Nested Learning / Hope | Different update frequencies | Not necessarily |
| Voyager | External skill library | Not in model weights |

## Scientific sources
- [Loss of plasticity in deep continual learning, Nature 2024](https://www.nature.com/articles/s41586-024-07711-7): CBP preserves plasticity on studied tasks; does not guarantee retention.
- [EWC](https://arxiv.org/abs/1612.00796)
- [Progressive Neural Networks](https://arxiv.org/abs/1606.04671)
- [Dynamically Expandable Networks](https://arxiv.org/abs/1708.01547)
- [O-LoRA](https://arxiv.org/abs/2310.14152)
- [Titans](https://arxiv.org/abs/2501.00663)
- [Nested Learning / Hope](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/)
- [Voyager](https://github.com/MineDojo/Voyager)

Implementation candidates: [Avalanche](https://github.com/ContinualAI/avalanche), [River](https://github.com/online-ml/river), [EasyCL](https://github.com/ECNU-ICALK/EasyCL), [L2P](https://github.com/google-research/l2p). Verify compatibility and versions before installation.

## Transfer to architectures
| Architecture | Candidate |
|---|---|
| N-gram, PPM | Adaptive counters, forgetting stale contexts |
| Weightless NN | Table updates |
| Reservoir / NGRC | Incremental readout coefficient learning |
| LSTM | CBP + Replay |
| RWKV, Mamba | Adapters + Replay, experimental plasticity restoration |
| Hymba | Separate component adaptation |
| Transformer | O-LoRA + Replay |
| Hope | Nested learning levels |

Transfer of CBP to complex architectures is unproven.

## Plasticity Benchmark
Checkpoints at 0, 100, 1,000 and 10,000 cycles. A cycle is a new data block with a fixed update budget; record examples, steps, time and energy. Separate train/validation/test and prevent leakage. Test old and new tasks on held-out data. Compare ordinary learning, Replay, CBP, CBP+Replay, LoRA, O-LoRA and expansion; controls are frozen and fresh models. Repeat with multiple seeds. Compare compatible methods with equal budgets; account for memory and adapter costs.

Metrics: quality gain on a new task under fixed budget, retention, forgetting, forward transfer, generalization, time, RAM, parameter growth, energy per acquired skill. Evaluate external memory separately from weight learning.

## Concept
Stable core + plastic blocks + external memory + renewal mechanism + automatic verification and rollback. Open-ended learning additionally requires new task generation, verifiable feedback and complexity control; unlimited development is unproven.

Status: analytical review and plan; no original tests. Exact published figures and CPU compatibility require verification.
