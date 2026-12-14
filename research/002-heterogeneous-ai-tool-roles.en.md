# Research 002. Assigning roles to AI architectures
Date: December 14, 2026. Status: engineering hypothesis, no original experiments.

## 1. Change of concept
Research 001 considered a single language core (RWKV). We now assign each architecture a specialized role callable by a large LLM. Like CPU, GPU, DSP and NPU, different executors address different tasks. The large LLM assigns tasks, selects executors and evaluates results. Implementations can be replaced without changing their contracts.

## 2. Role catalog
| Architecture | Strength | Role | Input | Result / LLM instruction |
|---|---|---|---|---|
| N-gram | Simple counters, fast updates | Predictor | Action history | Predict next action and return probabilities |
| PPM | Adaptive variable-length context | Pattern analyst | Character or token sequence | Find recurring contexts and predict continuation |
| CTW | Context model mixture | Probability estimator | Discrete history | Estimate next-event probability |
| PAQ | Predictor mixing | Archiver | Experience bytes | Compress losslessly |
| Weightless NN | Table-based learning | Recognizer | Encoded situation features | Identify familiar class or unknown situation |
| Reservoir Computing / ESN | Trainable readout | Observer | Telemetry stream | Detect deviations from expected behavior |
| NGRC | Nonlinear dynamics | Forecaster | State history | Predict future state |
| FNO | Field operator modeling | Simulator | Field, parameters and conditions | Approximate physical evolution |
| LSTM | Sequential dependencies | Event analyst | Time series | Identify dependencies and forecast events |
| RWKV | Fixed-state recurrent generation | Assistant | Instruction and text | Answer simple questions, process text, formulate results |
| Mamba | Linear sequence-length scaling | Stream analyst | Long sequence | Extract needed information from text or events |
| Hymba | Hybrid SSM and attention | Executor | Instruction and tool schema | Produce structured tool call |
| Transformer | Flexible context matching | Expert | Specialized task | Solve tasks requiring complex information matching |

These are role candidates, not proven winners. Each needs suitable training, representation and quality checks. PAQ may be CPU-expensive; RWKV fixed state does not guarantee exact fact retention; Mamba needs appropriate training for extraction; Hymba must not execute arbitrary commands autonomously. Architecture sources: [research 001](001-cpu-efficient-adaptive-ai-coprocessor.en.md).

## 3. Additional tools
| Technology | Role | Instruction |
|---|---|---|
| BM25 | Search engine | Find relevant documents |
| SPLADE | Sparse semantic search | Find semantic matches |
| LLMLingua-2 | Filter | Shorten text while retaining important facts and references |
| Vowpal Wabbit | Trainable dispatcher | Select executor from verified feedback |
| SQLite | Memory keeper | Store and retrieve experience |
| Python / C / Bash | Calculator | Perform exact computations or authorized system operations |

Not every tool needs to be a neural network.

## 4. Interface for the large LLM
Proposed logical functions (not an implemented API):
| Function | Purpose |
|---|---|
| search_information() | Search with sources |
| predict_event() | Probabilistic forecast |
| detect_anomaly() | Detect deviations |
| recognize_pattern() | Recognize patterns |
| analyze_document() | Extract facts and analyze |
| compress_information() | Compression or filtering; distinguish lossless and semantic modes |
| simulate_process() | Physical simulation |
| answer_question() | Answer simple questions |
| execute_action() | Invoke authorized tool |

Contracts describe inputs, outputs, limits, errors, cost and verifiable evidence. MCP is an invocation interface, not a learning algorithm. Dispatch by quality and cost; escalate when confidence is insufficient. System actions are permission-limited and checked.

```mermaid
flowchart TD
 L[Large LLM: task assignment] --> M[MCP: tool catalog]
 M --> S[Search and memory]
 M --> P[Prediction and recognition]
 M --> A[Analysis and filtering]
 M --> R[Answers and tool calls]
 S --> V[Verifiable results]
 P --> V
 A --> V
 R --> V
 V --> L
```

## 5. Practical scenario: server diagnosis using 10 GB of logs
1. BM25 indexes and retrieves potentially relevant records.
2. Weightless NN classifies known errors if a trained classifier exists.
3. Reservoir Computing detects telemetry anomalies.
4. Mamba analyzes selected event sequences.
5. LLMLingua-2 shortens secondary text while retaining source references.
6. RWKV prepares a preliminary report.
7. Large LLM combines evidence and proposes a probable cause verifiable against originals.

Illustrative workflow, not an executed experiment. Not all stages are mandatory; simple rules, grep and SQL may be cheaper. Savings have not been measured.

## 6. Next research
For each role identify the work currently done by a large LLM, published evidence and implementations, inputs and outputs, minimal sufficient algorithm, and comparisons of quality, latency, memory, energy and large-LLM token use. Review published results first, test remaining uncertainties only. Goal: a catalog of delegable intellectual functions, not an architecture ranking. Primary metric: total cost per correct task, including search, routing, verification and escalation.

## 7. Conclusion
AI Coprocessor (originally named AL Coprocessor) is a heterogeneous set of specialized intelligent tools. RWKV remains a language-assistant candidate, not a mandatory central core. Roles and system efficiency require validation; scientific novelty is not established.
