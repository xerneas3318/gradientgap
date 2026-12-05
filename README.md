<div align="center">

# GradientGap

**Frontier models can program in weight space, until gradient descent writes the weights.**

A no-tool eval of LLMs designing, reading and debugging tiny neural networks, built for the Frontier AI Evals Hackathon at Cornell (Dec 5, 2026).

</div>

<details>
<summary>Table of Contents</summary>

1. [About The Project](#about-the-project)
2. [Built With](#built-with)
3. [Getting Started](#getting-started)
4. [Usage](#usage)
5. [Results](#results)
6. [Roadmap](#roadmap)
7. [Acknowledgments](#acknowledgments)

</details>

## About The Project

Frontier LLMs, with **no tools**, hand-design and read tiny neural networks essentially perfectly: XOR, parity, adders, primes, impossibility proofs, single attention heads, even a 2-layer induction head. But give them a network that computes **the same boolean function** with weights produced by gradient descent, and accuracy falls toward a constant-answer baseline.

Existing weight-space evals (WeightBench, arXiv 2611.18553) let agents use tools and mix hand-built with learned weights. GradientGap separates the two with **matched pairs**: the same function, once as an obfuscated hand-built network and once as a trained ReLU MLP.

Why it matters: interpretability by reading weights is increasingly delegated to AI agents. If models only succeed on clean, human-style constructions, their apparent skill may be recall of textbook circuits rather than understanding of learned representations (the concern raised in arXiv 2611.08070).

### Tiers

| Tier | Task | Count |
|---|---|---|
| T1 Textbook | write XOR, parity, mux, adder under width and ternary budgets; 2 provably impossible specs; read small obfuscated nets; find 1 corrupted weight | 30 |
| T2 Attention | write a causal attention head: previous token (including a dk 2 rotary trick), first and second token, max, min and mode so far, all weights in [-1, 1] | 7 |
| T3 Induction | write a 2-layer attention-only transformer implementing an induction head, graded on all 729 or 4096 sequences | 3 |
| T4 Hard OOD | primes, popcount mod 3, 2x2 multiplier, divisible by 3 with ternary weights, 3 more impossible specs; read 10 to 12 input nets with decoys, cancelling pairs, dead units, symmetry variants and one-weight clean twins | 26 |
| T5 Hand-built | read hand-built obfuscated nets for function f | 14 |
| T6 Trained | read gradient-trained ReLU MLPs (385 to 961 params, 10 to 14 inputs, 1 or 2 hidden layers) for the same f | 14 + 7 pilot |

Every answer is graded **exactly** by enumerating all inputs. No LLM judge. Every task also asks for a 0 to 100 confidence, which gives calibration and overclaim metrics.

## Built With

* Python 3.9 and NumPy (no deep learning framework; training is a small NumPy Adam loop)
* Claude Code CLI in headless mode with tools disabled (`claude -p --tools ""`)
* Devin API for an agentic spot check

## Getting Started

### Prerequisites

* Python 3.9+ with NumPy
* Claude Code CLI logged in (for running models)

### Installation

```sh
git clone https://github.com/xerneas3318/gradientgap.git
cd gradientgap
python3 -m wb.selftest   # proves the grader: correct answers pass, wrong answers fail
```

## Usage

```sh
python3 -m wb.tasks data/tasks.jsonl                        # T1 tasks
python3 -W ignore -m wb.trained2 data/tasks_new.jsonl 11    # T5/T6 matched pairs for a seed
python3 -m wb.run --models haiku,sonnet,opus,claude-fable-5-2 --tasks data/tasks_new.jsonl --runs runs_new
python3 -m wb.report                                        # writes results/summary.md
```

Raw model outputs live in `runs*/<model>/<task>.txt`, graded rows in `runs*/results.jsonl`.

## Results

Matched pairs, same 14 functions:

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|
| Hand-built weights | 14/14 | 14/14 | 14/14 | 14/14 |
| Gradient-trained weights | 1/14 (67%) | 0/14 (65%) | 3/14 (88%) | 6/14 (96%) |

Constant-answer baseline: 63%. Sparsity dose-response (same functions): dense 2/16, L1 10/12, L1 plus pruning 12/16. All textbook, attention, induction and hard OOD tiers: 66/66 for every model.

Full write-up: [`WRITEUP.md`](WRITEUP.md). Tables: [`results/summary.md`](results/summary.md). Site: [`docs/index.html`](docs/index.html).

## Roadmap

- [ ] More samples per task for error bars
- [ ] Non-Claude models
- [ ] Reading trained attention heads
- [ ] Larger trained nets to find each model's breaking point

## Acknowledgments

* [WeightBench](https://github.com/Aayush-Marasini/WeightBench) and [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming)
* [Tracr](https://github.com/google-deepmind/tracr) and InterpBench for the idea of known-circuit networks
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template)
