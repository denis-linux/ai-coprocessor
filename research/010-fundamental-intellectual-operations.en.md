# 010. Fundamental intellectual operations and computational requirements

Concept by Denis Konovalov, December 15, 2026. Engineering hypothesis; no controlled measurements yet. Extends research 009.

## Objective
Determine the minimum sufficient computational resources for each intellectual operation.

| Operation | Hypothesized need for a large LLM |
|---|---|
| Search and memory | Low |
| Filtering | Low to medium |
| Known-formula calculation | None |
| Known instruction execution | Low |
| Verbalizing a completed solution | Low to medium |
| Choice under known criteria | Low if search is tractable |
| Discovering unknown criteria | Potentially high |
| Understanding ambiguous intent | Potentially high |
| Solving unfamiliar tasks | Potentially high |
| Discovering non-obvious relationships | Potentially high |
| Hypothesis generation | Potentially high |
| Evaluating uncertain consequences | Potentially high |

These are hypotheses. A known algorithm may itself require substantial computation without requiring an LLM.

## Five candidate fundamental operations
1. Goal formation: identify the intended outcome.
2. Relationship discovery: combine knowledge and identify patterns.
3. Solution invention: find a method for an unfamiliar task.
4. Decision-making under uncertainty: choose actions with incomplete information.
5. Metacognition: detect knowledge gaps and errors and determine how to resolve them.

Choice itself need not require a large model when criteria are known; search complexity and evaluation costs still matter.

## Architecture
Large LLM as manager and solver; heterogeneous coprocessor executors for search, memory, calculations, filtering, verbalization, routing and skills, exposed via independent MCP interfaces.

Request → operation classification → minimum sufficient executor → validation → result. Escalate failures. Store newly discovered algorithms as reusable skills only after validation.

Example: an LLM designs a Linux diagnostic procedure once; subsequent applicable diagnostics run as scripts.

## Hypothesis
Large models may be especially valuable when a solution method is unknown. Once a verified algorithm exists, its execution can often be delegated. This does not imply all intelligence reduces to unknown algorithms or that model size guarantees discovery.

## Validation
Build task sets varying novelty, ambiguity, data volume and search complexity. Compare rules, C/Python/Bash, retrieval, statistical models, small and large LLMs. Find the cheapest executor meeting predefined quality thresholds. Measure accuracy, completeness, p50/p95 latency, CPU time, RAM, energy when available, validation and fallback costs. Compare first-time problem solving with repeated skill execution, including development and maintenance costs. Pin versions and settings, use held-out tasks and test generalization.

Deliverable: operation × difficulty × executor × quality × cost matrix. Optimize total cost per correct task, not model size alone.

Scientific novelty and applicability require literature review and controlled experiments.
