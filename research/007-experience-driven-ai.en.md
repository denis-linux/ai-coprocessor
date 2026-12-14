# 007. Experience-driven AI: learning from own and others' mistakes

Date: December 15, 2026. Literature review; no original experiments.

## Objective
Acquire new skills, correct errors during execution, learn from other agents' failures without repeating them, retain prior skills and control CPU cost. Distinguish external experience learning from neural weight updates.

## Existing research and implementations
| Project | Mechanism | Evidence / availability |
|---|---|---|
| ExpeL | Extract reusable rules from successful and failed trajectories; retrieve past experience without weight updates | AAAI 2024; public code |
| Agent-R | MCTS-generated correction trajectories and iterative self-training | Three interactive environments; public archived repository |
| Sentry | External failure detection, conditional retrieval, repair verification and lesson storage | October 2026 preprint; full implementation release not confirmed |
| XferAgent | Local and shared experience graphs, compatibility-aware cross-agent transfer | October 2026 preprint; code not confirmed |
| AgentHER | Relabel failed trajectories with goals actually achieved | Public code and manuscript; not proof of correction of original task |

Sources:
- [ExpeL paper](https://arxiv.org/abs/2308.10144), [code](https://github.com/LeapLabTHU/ExpeL). Authors report improvements over Act/ReAct on HotpotQA, ALFWorld and WebShop; no weight updates.
- [Agent-R paper](https://arxiv.org/abs/2501.11425), [code](https://github.com/ByteDance-Seed/Agent-R). Authors report +5.59% over baselines; repository archived October 20, 2025. MCTS and fine-tuning may be expensive.
- [Sentry paper](https://arxiv.org/abs/2610.02994), [repository](https://github.com/nuglifeleoji/Sentry). Reported average relative improvement 37% over runtime-intervention baseline, 39% over context-evolution baseline on two shared benchmarks, 81.7% recovery across 939 detected failures, 1.54x base-agent token usage. Full code availability unconfirmed: inspected repository documentation still announces forthcoming release. Conditional retrieval matters: injecting all lessons can hurt.
- [XferAgent](https://arxiv.org/abs/2610.19581). Authors report improved transfer across heterogeneous agent frameworks and cumulative success over successive passes. No verified implementation or exact numerical result in this review.
- [AgentHER](https://github.com/alphadl/AgentHER), [manuscript](https://openreview.net/pdf/51185bb98b1ad9819c08318b9d93ea0c1c56c96d.pdf). Hindsight goal relabeling produces training examples; do not relabel original failures as successful original tasks.
- [Experience-driven agents survey catalog](https://github.com/xiaohuiyan/awesome-experience-driven-agents): 271 works, 69 with public code according to catalog.
- Related: [Reflexion](https://arxiv.org/abs/2303.11366), [Voyager](https://github.com/MineDojo/Voyager), [Continual Backpropagation](https://www.nature.com/articles/s41586-024-07711-7), [Nested Learning](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/). See research 003.

## Proposed architecture
Own and imported trajectories → error detector → lesson extraction → independent verification → local/shared experience store → conditional retrieval → executor → verified feedback. Store provenance, task/environment/version, failure signature, evidence, correction, applicability, verification status and cost. Quarantine unverified imported lessons; reject unsafe or incompatible actions. Preserve conflicting evidence and retire obsolete lessons. Use SQLite/FTS and simple checks first; MCP exposes retrieval and verified lesson submission. LLM analysis only when needed. Periodic adapter training optional after sufficient verified data; replay and regression tests required.

## Selection
Start with ExpeL as available research implementation, Sentry as runtime design reference, XferAgent as cross-agent transfer design reference. Agent-R is a later parametric-learning candidate. AgentHER is optional data augmentation. These are agent-system architectures, not new neural backbones; CPU feasibility of the memory layer does not establish CPU feasibility of all LLM calls or training.

## Experiment plan
Use Linux troubleshooting tasks with deterministic tests in an isolated environment. Split tasks by failure family and hold out new variants. Compare frozen baseline, own experience only, imported experience only, combined experience, and conditional vs unconditional retrieval. Import traces from a separate agent without allowing the target to execute the original failed task. Measure first-attempt success, repeated-error rate, recovery rate, held-out transfer, old-skill retention, false lessons, tokens, latency, peak RAM, energy if available, and cost per correct task. Check at 100/1000/10000 cycles where feasible, equalize budgets and report seeds. Include simple rule/grep/SQL baselines. No training or benchmark executed; no claim of indefinite learning or superiority on AVX2.
