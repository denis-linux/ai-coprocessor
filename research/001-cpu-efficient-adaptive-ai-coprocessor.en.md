# Research 001. CPU-efficient adaptive AI coprocessor architecture

Date: December 14, 2026 | Status: analytical review, no original experiments.

## 1. Objective and problem statement
The goal is not to replace a large LLM but to offload its work: a local assistant understands instructions, answers simple questions, searches and filters data, invokes tools, and escalates difficult tasks to a stronger model. The analogy is a specialized coprocessor or household appliance performing a narrow task more cheaply than general intelligence.
Target: Linux, older x86-64 Xeon CPUs with AVX2, CPU-only, potentially two home nodes. Requirements: low latency, RAM and energy consumption; large corpus processing; inexpensive continual learning; answer generation. GPU optional. C/C++ preferred on the critical path.

## 2. Methodology
Start with the desired useful function. Find existing research and implementations; formulate a transfer hypothesis; seek supporting and contradictory evidence; refine the architecture. Do not prototype before selecting candidates. Separate published results, engineering hypotheses and original measurements. No original tests at this stage; links were collected during discussion and not all were rechecked.

## 3. From weather forecasting to language
Predicting the next state of a dynamical system and the next token share an autoregressive formulation, but weather is continuous and language discrete. Token IDs cannot be treated as physical quantities; categorical features or embeddings are needed.

| Method | Strengths | Limitations |
|---|---|---|
| LIM | Linear dynamics, inexpensive computation | Limited nonlinear expressiveness |
| Reservoir Computing / ESN | Frozen reservoir, trainable readout | Limited memory and language quality |
| NGRC | Nonlinear autoregression, simple features | Feature dimensionality growth; language transfer unproven |
| ConvLSTM | Spatiotemporal dynamics | Training recurrent weights |
| FNO / FourCastNet | Spectral field processing | Not a ready-made language model |
| SSM | Compact state, sequential dynamics | Loss of long-context details |

Sources:
- [Next generation reservoir computing, 2021](https://www.nature.com/articles/s41467-021-25801-2). Authors report substantial cost reductions on particular dynamical tasks (33–162× was mentioned in discussion; do not transfer to text without verification).
- [FourCastNet](https://arxiv.org/abs/2202.11214).
- [Fourier Neural Operator](https://arxiv.org/abs/2010.08895).
- [FNet](https://arxiv.org/abs/2105.03824): Fourier transforms replace attention in an encoder; authors report 92–97% of BERT quality on GLUE, not evidence of generative LLM efficiency.
- [Learning grammatical structure with Echo State Networks, 2007](https://www.sciencedirect.com/science/article/pii/S0893608007000354): grammatical prediction, not proof of modern LLM quality.

Hypothesis: dynamical-system methods may provide inexpensive language mechanisms, but meteorological results cannot be transferred directly.

## 4. Adaptive statistical language models
| Method | CPU inference (estimate) | Online learning | Role |
|---|---|---|---|
| Adaptive N-gram | Very inexpensive | Counters | Baseline |
| PPM | Inexpensive | Context updates | Repeated sequence prediction |
| CTW | Inexpensive at bounded depth | Tree updates | Context mixture |
| PAQ | More costly than PPM | Adaptive mixing | Hybrid predictors |
| Weightless NN | Inexpensive with bounded memory | Tables | Classification |
| ESN | Reservoir-dependent | LMS/RLS or readout | Narrow neural processing |
| NGRC | Feature-count-dependent | Linear readout | Experimental alternative |

PPM, PAQ and CTW are related to compression: probability predictions determine expected coding length. PAQ typically predicts bits; token adaptation requires separate design. KenLM is a fast static baseline, not ready-made online learning.
- [Human languages trade off complexity against efficiency](https://doi.org/10.1371/journal.pcsy.0000032): previous discussion recorded training times for a median-length document (PPM2/6 0.1 s; PAQ 54.5 s; LSTM 98.5 s; Transformer 2.24M 150.5 s, 19.1M 1252.5 s, 279M 37759.8 s). These review notes require checking against the original table; quality is not matched, so do not treat them as universal speedups.
- [KenLM](https://github.com/kpu/kenlm), [PPMd](https://github.com/miurahr/pyppmd), [PAQ](https://github.com/hxim/paq8px), [ReservoirPy](https://github.com/reservoirpy/reservoirpy).

Hypothesis: statistical methods are useful narrow tools, not the primary conversational intelligence.

## 5. Generative architectures
| Architecture | CPU | Long sequences | Fine-tuning | Answers |
|---|---|---|---|---|
| PPM/N-gram | Excellent candidate | Limited context | Very easy | Weak |
| ESN/NGRC | Dimension-dependent | Limited memory | Easy readout | Unproven for general dialogue |
| LSTM | Size-dependent | Limited memory | Gradient-based | Possible |
| Mamba | Promising | Linear scaling | Gradient-based | Possible |
| RWKV | Promising | Fixed decoding state | Gradient-based/LoRA | Possible |
| Hymba | Requires verification | Hybrid cache | Gradient-based | Possible, tool calling |
| Transformer | Size/quantization-dependent | KV cache, attention | Gradient-based/LoRA | Strong baseline |

Qualitative table, not a measured ranking.
- [Mamba](https://arxiv.org/abs/2312.00752), [code](https://github.com/state-spaces/mamba): authors report up to 5× throughput over compared Transformers; not a CPU guarantee.
- [RWKV](https://arxiv.org/abs/2305.13048), [code](https://github.com/BlinkDL/RWKV-LM): recurrent inference, state does not grow with sequence length, per-token decoding cost independent of history length for a fixed architecture. Reading N tokens still requires order-N work. State does not guarantee exact fact recall. Small RWKV-7 is a candidate; verify checkpoint, Russian language and runtime.
- [Hymba](https://arxiv.org/abs/2411.13676), [code](https://github.com/NVlabs/hymba): hybrid SSM and attention. Authors report 3.49× throughput and 11.67× smaller cache versus Llama 3.2 3B in their GPU configuration. Do not transfer to AVX2. Discussion noted BFCLv2 (Hymba 1.5B 46.4%, Qwen2.5 1.5B 43.85%, SmolLM2 1.7B 22.83%, Llama 3.2 1.2B 20.27%); verify versions and original protocol before citing.

Preliminary choice: RWKV as generative core, Mamba and Hymba as alternatives, small quantized Transformer as mandatory control. RWKV speed advantage on the target CPU is unproven.

## 6. Assistant research iterations
1. [LLMLingua-2](https://arxiv.org/abs/2403.12968), [code](https://github.com/microsoft/LLMLingua): token utility classification instead of generation. Authors report 2–5× compression and 1.6–2.9× end-to-end speedup in their conditions. Hypothesis: filter before expensive calls, retain originals and references.
2. [BEIR](https://arxiv.org/abs/2104.08663): BM25 is a strong retrieval baseline; neural ranking may improve quality at computational cost. [SPLADE](https://arxiv.org/abs/2107.05720) is sparse semantic retrieval. Hypothesis: index once, search the entire corpus, rerank only candidates. Mentioned SPLADE speedup up to 30× requires exact source and conditions.
3. [RouteLLM](https://arxiv.org/abs/2406.18665), [code](https://github.com/lm-sys/RouteLLM): routing between strong and weak models; up to 85% cost reduction while retaining 95% of GPT-4 quality in particular conditions. Hypothesis: escalate according to complexity and risk.
4. [Vowpal Wabbit](https://github.com/VowpalWabbit/vowpal_wabbit): online learning, contextual bandits. Hypothesis: learn tool selection from verified feedback instead of retraining the LLM after each request.
5. [Voyager](https://arxiv.org/abs/2305.16291), [code](https://github.com/MineDojo/Voyager); [ExpeL](https://arxiv.org/abs/2308.10144): accumulate skills and experience without updating all weights. [SkillCraft](https://github.com/shiqichen17/SkillCraft) is an additional candidate from discussion; claimed savings up to 80% of tokens require independent source verification. Hypothesis: reuse verified skills without calling the large LLM.

## 7. Selected concept
```mermaid
flowchart TD
 A[Request] --> B[Local RWKV assistant]
 B --> C[BM25 / SPLADE and external memory]
 C --> D[Filtering and evidence extraction]
 D --> E[Router / Vowpal Wabbit]
 E --> F[Verified tool]
 E --> G[Large LLM if needed]
 F --> H[Result verification]
 G --> H
 H --> I[Answer]
 H --> J[Experience and skill library]
 J --> E
```
MCP is a tool access interface, not a learning algorithm. External memory is not bounded by the model context window but requires indexing, storage and retrieval. Answers should reference original passages; compression does not replace verification. Unknown tasks are escalated to a stronger model. New skills are generated in isolation with tests and permission controls.

## 8. Continual learning
Separate three levels: (1) immediate index and memory updates; (2) router updates from verified results; (3) periodic language-core fine-tuning only when necessary, with replay and regression checks. LoRA/QLoRA, BitFit, layer freezing and [MeZO](https://arxiv.org/abs/2305.17333) are candidates, not guarantees of inexpensive CPU training. Do not automatically learn from unverified self-generated answers. For two nodes, first distribute independent tasks and indexing; synchronous training and adapter merging require separate network and quality evaluation.

## 9. Future validation plan (not executed)
Compare RWKV, Mamba, Hymba and a small Transformer of comparable quality; PPM/ESN as narrow baselines. Test Russian instructions, fact extraction, tool calls, long documents, false answers, abstention and escalation. Metrics: prefill/decode tok/s, p50/p95 latency, peak RSS, energy per correct task, recall@k, answer quality, escalation rate, large-LLM tokens, update cost and regressions. For predictors use perplexity with the same tokenizer and leakage-free tests; for assistants use end-to-end quality and savings at a fixed quality threshold. Corpus sizes from 64 KiB to 1 GiB and beyond; corpus size is not context length.

## 10. Conclusion
Main hypothesis: a small recurrent LLM + specialized tools + external memory + online-trained router may reduce total cost while retaining the usefulness of a large LLM. Components are known; novelty of the combination and AVX2 advantage are not established. A candidate has been selected, not a proven winner.
