# 009. Reasoning–Generation Decoupling (RGD)

Concept by Denis Konovalov, December 15, 2026. Status: engineering hypothesis.

## Objective
Avoid spending expensive model compute on verbalizing an already solved problem. Using a large model for routine wording is like delivering a fast-food order with a heavy truck instead of a bicycle.

## Architecture
User request → large LLM (reasoning) → compact instruction → small model (verbalization) → validation → user. Route easy requests directly to the small model. Use bounded fallback on failure.

The handoff includes the original task, facts, conclusions, constraints, exact values and output style. Preserve code, formulas and quotations verbatim when needed. Prefer deterministic formatting for templated answers.

Example: explain that operations fell from 1000 to 250 (75% reduction); do not claim latency fell by 75%.

## Cost model
Baseline = prefill + reasoning + N*c_large.
RGD = prefill_large + reasoning + K*c_large + prefill_small + M*c_small + validation + expected fallback.
For N=M=2000, K=100 and a tenfold token-cost difference, decoding costs 300 rather than 2000 units (85% savings before overhead). This is illustrative, not measured.

## Experiment
CPU-only Linux/x86-64, Xeon, llama.cpp; candidate Qwen3-32B and 0.6B/1.7B/4B models with suitable quantization. Compare large-only, small-only, RGD, validated RGD and deterministic formatting. Test handoff budgets of 32/64/128/256/512 tokens on arithmetic, explanations, logs, instructions and code. Pin versions, settings, threads and test sets. Measure end-to-end p50/p95 latency, TTFT, CPU time, RAM, energy where available, accuracy, completeness and fallback frequency. Separate cold and warm runs; use reference answers, code tests and blind evaluation.

Provisional target: at least 30% total cost or latency reduction with at most two percentage points of accuracy loss. Report confidence intervals and critical errors separately.

## Related work and limitations
Routing selects a model, cascading escalates tasks, planner–executor separates planning and execution, speculative decoding verifies proposed tokens. RGD studies verbalization of a completed solution. Novelty is unverified; literature review is required. Small models may distort facts, and validation or model loading may erase savings.

## Integration
Add a verbalizer role with an independent MCP interface to the heterogeneous AI Coprocessor. The key question is the minimum sufficient information needed to transfer a solution without losing answer quality.
