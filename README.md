# GradientGap

<div align="center">

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-only-013243?style=flat-square&logo=numpy)](https://numpy.org/)
[![Grader: exact](https://img.shields.io/badge/Grader-exact%20enumeration%2C%20no%20LLM%20judge-2E7D32?style=flat-square)](#grading)
[![Selftest](https://img.shields.io/badge/Selftest-141%2F141-2E7D32?style=flat-square)](#reproduction)
[![Frontier AI Evals Hackathon 2026](https://img.shields.io/badge/Frontier%20AI%20Evals%20Hackathon-Cornell%202026-b31b1b?style=flat-square)](https://frontieraievals.com/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gap-dark.png">
  <img src="docs/figures/gap-light.png" width="680" alt="Exact passes on 14 matched pairs: every model passes 14 of 14 hand-built networks; on trained networks Haiku passes 1, Sonnet 0, Opus 3 and Fable 6">
</picture>

**Frontier models can program in weight space, until gradient descent writes the weights.**

</div>

GradientGap is a no-tool evaluation of whether large language models can recover the function computed by a small neural network from its weights alone. Models read hand-built networks without error. Given a gradient-trained network that computes the same boolean function, their accuracy falls toward that of a constant answer. Every response is graded exactly by enumerating all inputs; no model is used as a judge.

## Contents
- [Abstract](#abstract)
- [Quick start](#quick-start)
- [Method](#method)
  - [Evaluation pipeline](#evaluation-pipeline)
  - [Task tiers](#task-tiers)
  - [Matched pairs](#matched-pairs)
  - [Grading](#grading)
  - [Tool isolation](#tool-isolation)
- [Results](#results)
  - [Matched pairs](#matched-pair-results)
  - [Saturated tiers](#saturated-tiers)
  - [Sparsity dose-response](#sparsity-dose-response)
  - [Breaking point](#breaking-point)
  - [Calibration](#calibration)
  - [Discrimination](#discrimination)
- [Repository layout](#repository-layout)
- [Reproduction](#reproduction)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [Authors](#authors)

## Abstract

GradientGap measures whether language models, without tools, can recover the function computed by a small neural network from its weights. Frontier models design and read textbook constructions (XOR, parity, adders, prime detectors, provably impossible specifications, single attention heads and a two-layer induction head) with no failures across 66 tasks and four models. Existing weight-space evaluations such as WeightBench (arXiv 2611.18553) permit tools and mix hand-built with learned weights, and therefore do not distinguish the two regimes.

GradientGap distinguishes them with matched pairs: 14 boolean functions of 10 to 14 inputs, each presented once as an obfuscated hand-built network and once as a gradient-trained ReLU MLP (385 to 961 parameters) with an identical truth table. All four models pass 14 of 14 hand-built networks. On the trained networks they pass 1, 0, 3 and 6 of 14, and the two smaller models perform near the 63 percent accuracy of a constant answer. Training the same functions with an L1 penalty, which concentrates the computation in a few large weights and live units, restores readability (2 of 16 dense versus 12 of 16 after L1 and pruning). The stronger models remain confident when wrong, with mean self-reported confidence of 57 to 64 on failed trained reads, even though every model identifies which of two networks was trained in 14 of 14 cases.

These results bear on automated interpretability. If models succeed only on localized, construction-like circuits, evaluations built from planted circuits overstate their ability to read learned representations.

## Quick start

```bash
git clone https://github.com/xerneas3318/gradientgap.git
cd gradientgap
python3 -m wb.selftest        # reference answers pass and wrong answers fail, for every task file
python3 -m wb.report          # rebuilds results/summary.md from the graded runs
```

The grader requires only NumPy. Running models additionally requires the Claude Code CLI (see [Reproduction](#reproduction)).

## Method

### Evaluation pipeline

```mermaid
flowchart LR
    F["Random boolean function f<br/>(DNF, 10 to 14 inputs)"] --> H["Hand-built network<br/>compile, rescale, add decoys"]
    F --> T["Trained network<br/>ReLU MLP fit by Adam"]
    H --> P["Prompt: weights as JSON"]
    T --> P
    P --> M["Model, no tools<br/>returns formula and confidence"]
    M --> G["Exact grader<br/>enumerate all 2^n inputs"]
    F --> G
    G --> R["Pass or fail, accuracy,<br/>calibration"]
```

### Task tiers

| tier | task | count |
|---|---|---:|
| T1 Textbook | write XOR, parity, mux, adder under width and ternary budgets; 2 provably impossible specifications; read small obfuscated networks; locate 1 corrupted weight | 30 |
| T2 Attention | write a causal attention head: previous token (including a dk = 2 rotary construction), first and second token, max, min and mode so far, all weights in [-1, 1] | 7 |
| T3 Induction | write a 2-layer attention-only transformer implementing an induction head, graded on all 729 or 4096 sequences | 3 |
| T4 Hard OOD | primes, popcount mod 3, 2x2 multiplier, divisibility by 3 with ternary weights, 3 further impossible specifications; read 10 to 12 input networks with decoys, cancelling pairs, dead units, symmetry variants and one-weight clean twins | 26 |
| T5 Hand-built | read hand-built obfuscated networks for function f | 14 |
| T6 Trained | read gradient-trained ReLU MLPs (385 to 961 parameters, 10 to 14 inputs, 1 or 2 hidden layers) for the same f | 14 + 7 pilot |

### Matched pairs

Each target f is a random disjunctive normal form over 10 to 14 inputs. Both networks of a pair compute f exactly; they differ in how the weights were produced.

```mermaid
flowchart TB
    F["f = (x0 and not x3) or (x2 and x5 and x7) or ..."]
    F --> HB["<b>Hand-built</b><br/>one threshold unit per clause<br/>positive rescaling, small distractor weights,<br/>a dead unit, permuted hidden units"]
    F --> TR["<b>Gradient-trained</b><br/>ReLU MLP, 1 or 2 hidden layers<br/>NumPy Adam until the rounded<br/>truth table equals f"]
    HB --> Q{"Same truth table,<br/>verified by enumeration"}
    TR --> Q
```

The model receives the network as JSON and returns a boolean expression over `x0 ... x{n-1}` together with a confidence between 0 and 100.

### Grading

- Every answer is checked exactly by enumerating all inputs (up to 65,536 rows) or all sequences (up to 6,561). No language model is used as a judge.
- `python3 -m wb.selftest` verifies, for every task file, that a reference answer passes and a wrong answer fails (141 of 141).
- Impossible specifications are accompanied by written proofs and, where the space is finite, a brute-force check.
- Ground truth for a trained network is its own truth table after rounding, verified equal to the target function. Output margins range from 1.9 to 4.6, and truth tables are unchanged when weights are rounded to 2 decimals on 14 of 14 networks.

### Tool isolation

Models are invoked through `claude -p` with tools disabled. Disabling built-in tools alone still exposed MCP connector tools, so all 511 run transcripts were audited. One run made an empty MCP call with no code executed and was rerun. All runs now use `--strict-mcp-config`, which exposes no tools.

## Results

Models: Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2. No tools and one sample per task unless noted. Complete tables are in [`results/summary.md`](results/summary.md); figures are generated by [`docs/figures/make_figures.py`](docs/figures/make_figures.py).

### Matched-pair results

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---:|---:|---:|---:|
| Hand-built, exact pass | 14/14 | 14/14 | 14/14 | 14/14 |
| Trained, exact pass | 1/14 | 0/14 | 3/14 | 6/14 |
| Trained, mean truth-table accuracy | 67% | 65% | 88% | 96% |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/accuracy-dark.png">
  <img src="docs/figures/accuracy-light.png" width="620" alt="Mean truth-table accuracy on trained networks: Haiku 67%, Sonnet 65%, Opus 88%, Fable 96%, against a 63% constant-answer baseline">
</picture>
</p>

A constant answer attains 63 percent accuracy on the trained set. A pilot seed of 7 further trained networks yields 0, 0, 2 and 5 of 7.

### Saturated tiers

Across T1 to T4 (66 tasks, 264 runs), every model passes every task, including correct refusals of all 5 provably impossible specifications. Textbook weight-space programming is solved without tools; the remaining difficulty lies in learned weights.

### Sparsity dose-response

The same 4 functions were trained three ways. Exact passes are pooled across the four models.

| training | nonzero weights | pass |
|---|---:|---:|
| Dense | about 95% | 2/16 |
| L1 regularized | about 85% | 10/12 |
| L1, then pruned (function kept exact) | about 7% | 12/16 |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sparsity-dark.png">
  <img src="docs/figures/sparsity-light.png" width="620" alt="Exact pass rate: dense 2 of 16, L1 regularized 10 of 12, L1 then pruned 12 of 16">
</picture>
</p>

L1 leaves most weights nonzero but places 98 to 99 percent of the weight mass in the largest 10 percent of weights, leaving approximately one live hidden unit per clause. Readability therefore tracks how localized the computation is rather than the raw count of nonzero weights.

### Breaking point

On larger trained networks (865 to 4,257 parameters, 16 inputs), Fable passes 2 of 5 and Opus 0 of 5.

### Calibration

| model | mean confidence, pass | mean confidence, fail | overclaims (fail at confidence 80 or above) |
|---|---:|---:|---:|
| Haiku 5.5 | 94 | 9 | 0 |
| Sonnet 5.5 | 96 | 20 | 0 |
| Opus 5.5 | 94 | 57 | 2 |
| Fable 5.2 | 94 | 64 | 1 |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/calibration-dark.png">
  <img src="docs/figures/calibration-light.png" width="620" alt="Mean confidence when correct is 94 to 96 for every model; when wrong it is 9 for Haiku, 20 for Sonnet, 57 for Opus and 64 for Fable">
</picture>
</p>

The smaller models effectively abstain when they fail. The stronger models overclaim, and every overclaim occurs on a trained network.

### Discrimination

When shown a hand-built and a trained network for the same function, every model identifies the trained network in 14 of 14 cases. Models therefore recognize learned weights, yet do not lower their confidence when reading them.

## Repository layout

| path | contents |
|---|---|
| `wb/net.py` | network format, forward pass, truth tables |
| `wb/tasks.py` | T1 tasks and the DNF compiler used for hand-built networks |
| `wb/attn.py` | T2 attention-head and T3 induction-head tasks |
| `wb/hard.py` | T4 hard out-of-distribution tasks |
| `wb/trained.py`, `wb/trained2.py` | trained-network generation and matched hand-built twins |
| `wb/sparsity.py` | L1 and pruning variants for the dose-response |
| `wb/nearinit.py` | near-initialization and surgical-edit variants |
| `wb/discrim.py` | trained-versus-hand-built discrimination tasks |
| `wb/grade.py` | exact grader |
| `wb/run.py` | model runner (no tools, parallel workers) |
| `wb/selftest.py` | grader verification: reference passes, wrong answer fails |
| `wb/report.py`, `wb/site.py` | results tables and the project page |
| `data/` | task files (JSONL) |
| `runs*/` | raw model outputs (`<model>/<task>.txt`) and graded rows (`results.jsonl`) |
| `results/` | summary tables |
| `docs/index.html`, `docs/figures/` | project page and README figures |
| [`WRITEUP.md`](WRITEUP.md), [`HANDOFF.md`](HANDOFF.md), [`citations.md`](citations.md) | write-up, open work and references |

## Reproduction

```bash
python3 -m wb.selftest                                      # grader verification
python3 -m wb.tasks data/tasks.jsonl                        # T1 tasks
python3 -W ignore -m wb.trained2 data/tasks_new.jsonl 11    # T5 and T6 matched pairs for a seed
python3 -m wb.run --models haiku,sonnet,opus,claude-fable-5-2 \
    --tasks data/tasks_new.jsonl --runs runs_new            # run models
python3 -m wb.report                                        # writes results/summary.md
python3 docs/figures/make_figures.py                        # README figures (requires matplotlib)
```

Model runs require an authenticated Claude Code CLI, which the runner invokes headless with tools disabled and `--strict-mcp-config`. Task generation is seeded, but regenerated functions depend on the exact sequence of random draws, so runs should be compared only on identical task files.

## Limitations

- **Sampling.** One sample per task. Fable's two samples on the identical 14 matched tasks scored 6 of 14 and 10 of 14, so the ordering between models is within noise. The hand-built versus trained gap (56 of 56 versus 10 of 56) is not.
- **Matching.** The networks in a pair share a truth table but not size or form. Hand-built networks use step units, 5 to 7 hidden units and 61 to 113 parameters; trained networks use ReLU, 16 to 96 hidden units and 385 to 961 parameters, with prompts 3 to 5 times longer. The hand-built obfuscation can also be undone by a short rule. Size-matched and distributed hand-built controls are in progress ([`HANDOFF.md`](HANDOFF.md)). Until they are complete, the result is best read as a contrast between localist and distributed networks rather than between hand-built and trained ones.
- **Models.** The main tables cover Claude models only, with a Devin agentic spot check and an open 12B model on a subset.
- **Scope.** Boolean functions and small networks only. Reading trained attention heads is future work.

## Acknowledgements

[WeightBench](https://github.com/Aayush-Marasini/WeightBench) and [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming). [Tracr](https://github.com/google-deepmind/tracr) and InterpBench for the idea of known-circuit networks. Developed at the Frontier AI Evals Hackathon (Cornell, December 2026).

## Authors

xerneas3318.
