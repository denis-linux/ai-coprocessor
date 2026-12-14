# 008. Practical applications of TTT-MLP 760M

December 15, 2026. Objective: identify a specialized role in AI Coprocessor rather than judge the architecture solely as a chatbot.

## Mechanism and published evidence
TTT uses a learned model as recurrent state and updates it through self-supervised learning on the input sequence. TTT-MLP uses a two-layer MLP; TTT-Linear uses a linear model. For fixed configuration, state size does not grow proportionally with history and sequence processing has linear complexity. This does not guarantee exact recall or permanent changes to base weights.
Sun et al., ICML 2025, evaluated 125M–1.3B models. TTT continued improving perplexity with longer context while the evaluated Mamba stopped improving after 16k. Preliminary speed advantage over Transformer at 8k applies to TTT-Linear; TTT-MLP faces memory I/O challenges. Do not extrapolate GPU results to CPU or this checkpoint. The official PyTorch runtime is not optimized for training.

## Local experiment
Checkpoint: RetentionLabs/TTT-MLP-760M-Base-Pile-8k (conversion of original model). Linux CPU, FP32, four threads, greedy decoding, up to 48 new tokens per test, independent generate() calls. 758528256 parameters, load 32.2075 s, peak RSS 4767.48 MiB (4.66 GiB).
| Test | Response | Seconds | Tokens |
|---|---|---:|---:|
| 7+5 | 10 | 12.688 | 48 |
| French capital | Paris, repeated | 12.704 | 48 |
| Linux | Imprecise, repeated definition | 12.374 | 48 |
| List files | ls -l | 12.757 | 48 |
| 2,4,8,16,32 | 64,128,256... | 11.866 | 48 |
| RAM | Confuses disk and RAM | 12.662 | 48 |
| dax=red with hint | Red, then blue | 5.305 | 19 |
| dax without hint | bright blue | 12.544 | 48 |
| Correct 6*8=42 | 6 times 8 | 2.466 | 9 |

364 tokens / 95.366 s = 3.82 tokens/s including prefill. Three unambiguously correct first continuations, one partial and five unsatisfactory; manual scoring, not a standardized benchmark. English base model, not instruction-tuned. No matched Transformer control, repetitions, thread sweep or long-context measurements. State was not carried between calls, so this does not test lasting learning. Remote code was not audited; revision and dependency versions were not pinned.

## Strengths and candidate roles
| Role | Mechanism | Evaluation |
|---|---|---|
| Log stream predictor | Local pattern adaptation | Next-event NLL, throughput |
| Anomaly detector | Unexpected events may have high NLL | PR-AUC, recall at fixed FPR, delay |
| Long text analysis | Compact state and contextual adaptation | Perplexity by length, separate fact retrieval accuracy |
| Autocomplete | Token prediction | Top-k, keystroke savings |
| Telemetry | Regime adaptation after event encoding | MAE/classification error, adaptation time |
| Lossless compression | Token probabilities for arithmetic coder | Total size including overhead, exact recovery, speed |

All roles are hypotheses, not demonstrated advantages over simpler algorithms. This is not a ready-made anomaly detector, semantic search engine, summarizer or numerical forecaster. Adaptation may conceal persistent anomalies. Current results do not support autonomous agent use.

## Next experiment (not executed)
Prioritize log streams. Chronological train/calibration/test split, no leakage, template normalization, labeled faults and regime shifts. Compare N-gram/PPM, static rules, TTT-Linear, TTT-MLP and matched Transformer/Mamba. Compare reset, persistent state and disabled adaptation if supported. Measure NLL with common tokenizer or bits/byte, PR-AUC, false alarms, adaptation time, RAM, prefill/decode, throughput, p95 and energy where available. Context 512/2k/8k, longer only after verifying support; same precision, data, hardware, 1/2/4/8/16/max threads, warmup and repetitions. Separately test state transfer across chunks, serialization/restoration, old-skill regression and stream isolation. State adaptation is not permanent learning. Optimize cost per correct result, not just tokens/s. Reject the role if a simple baseline matches performance.

## Sources
- https://proceedings.mlr.press/v267/sun25h.html
- https://arxiv.org/abs/2407.04620
- https://github.com/test-time-training/ttt-lm-pytorch
- https://github.com/test-time-training/ttt-lm-kernels
- https://huggingface.co/RetentionLabs/TTT-MLP-760M-Base-Pile-8k

Conclusion: candidate adaptive stream predictor, not a demonstrated continually developing intelligence core. No additional runs after the supplied log.
