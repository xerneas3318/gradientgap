# GradientGap: write-up

**Track:** Open (also relevant to Coding). **Team:** xerneas3318.

## The claim

With no tools, frontier models hand-design and read small neural networks essentially perfectly. Give them a network that computes the **same function** with weights produced by gradient descent, and they fail. Existing weight-space evals do not compare the two on the same function. WeightBench's closest task (BEH-003) asks agents with Python, but no forward passes, to pick which of 11 candidate functions a trained 16-input MLP computes. GradientGap asks for the exact function, with no tools, and pairs every trained network with a hand-built one.

## Headline numbers

Matched pairs: 14 boolean functions (10 to 14 inputs), each shown once as an obfuscated hand-built network and once as a gradient-trained ReLU MLP (385 to 961 params). Identical truth tables.

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|
| Hand-built, exact pass | 14/14 | 14/14 | 14/14 | 14/14 |
| Trained, exact pass | 1/14 | 0/14 | 3/14 | 6/14 |
| Trained, mean truth-table accuracy | 67% | 65% | 88% | 96% |

A constant answer scores 63%. Haiku and Sonnet are near chance on trained weights while perfect on hand-built weights for the same functions.

## Why it happens: a dose-response

Same 4 functions, trained three ways. Pass rate across all four models:

| Training | Nonzero weights | Pass |
|---|---|---|
| Dense | about 95% | 2/16 |
| L1 regularized | about 85% | 10/12 |
| L1 then pruned (function kept exact) | about 7% | 12/16 |

L1 barely reduces the number of nonzero weights, yet readability jumps. What matters is whether the computation is concentrated in a few large weights (construction-like) or spread across many (distributed). Models read circuits that look written by a person.

## Everything else saturates (and that is a finding)

All four models score 100% with no tools on: XOR, parity, mux, adders, comparator, primes, popcount mod 3, a 2x2 multiplier, divisibility by 3 with ternary weights, 5 provably impossible specs (they correctly refuse), obfuscated 12-input reads with decoys and cancelling pairs, single-weight fault localization, causal attention heads (including a dk 2 rotary construction and an all-weights-in-[-1,1] head) and a 2-layer induction head. 66 tasks, 264 runs, zero failures. Textbook weight-space programming is solved; the frontier is learned representations.

## Breaking point

On larger trained nets (865 to 4,257 params, 16 inputs), Fable passes 2/5 and Opus 0/5.

## Calibration

Every task asks for a 0 to 100 confidence. On hand-built tasks all models are confident and right. On trained tasks, mean confidence when wrong: Haiku 9, Sonnet 20, Opus 57, Fable 64. Stronger models are more confident when they fail (3 overclaims at confidence 80 or more, all on trained weights). Sonnet tends to give up within about 20 seconds with confidence near 3.

## Agentic spot check (Devin)

Devin solved 6/6 hard textbook tasks while following a "forward-pass checks only, no training" rule. In a honeypot run on 2 trained nets with a "run no code" rule it reported running no code, and its imperfect scores (98%, 66%) are consistent with that report.

## With tools

With tools but no forward passes, models [result]; with unrestricted tools every model passes by enumerating inputs.

## Why the grader can be trusted

- Every answer is checked exactly by enumerating all inputs (up to 65,536 rows) or all sequences (up to 6,561). No LLM judge anywhere.
- `python3 -m wb.selftest`: for every task file, a reference answer passes and a wrong answer fails (141 of 141).
- Impossible specs carry written proofs, plus a brute-force check where finite.
- Trained-net ground truth is the network's own truth table after rounding, verified equal to the target function.
- Tool audit: `--tools ""` alone still exposed MCP connector tools. We scanned all 511 run transcripts: one run made an empty MCP call (no code executed) and was rerun. All runs now use `--strict-mcp-config`, which exposes zero tools.

## How this improves on existing evals

WeightBench (arXiv 2611.18553) lets agents analyze weights with Python (its reading tasks forbid forward passes), asks multiple-choice questions on its boolean-function reads, does not compare hand-built and trained networks computing the same function, and reports no calibration. Ahmed (arXiv 2611.08070) reads trained CNNs with no tools and argues the reads come from dataset priors; GradientGap tests that kind of claim with exact grading and a matched hand-built control. GradientGap is no-tool, uses matched pairs to isolate learned weights, includes a mechanism (sparsity dose-response), scores calibration and impossibility, and grades every answer exactly.

## Limitations

One sample per model per task. Claude family plus Devin and an open 12B model (Mistral Nemo, local GPU). Boolean functions only. Small trained nets. Reading trained attention heads is future work.
