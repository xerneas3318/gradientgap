# GradientGap

<div align="center">

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-only-013243?style=flat-square&logo=numpy)](https://numpy.org/)
[![Grader: exact](https://img.shields.io/badge/Grader-exact%20enumeration%2C%20no%20LLM%20judge-2E7D32?style=flat-square)](#grading)
[![Selftest](https://img.shields.io/badge/Selftest-141%2F141-2E7D32?style=flat-square)](#reproduction)
[![Frontier AI Evals Hackathon 2026](https://img.shields.io/badge/Frontier%20AI%20Evals%20Hackathon-Cornell%202026-b31b1b?style=flat-square)](https://frontieraievals.com/)

**Frontier models can program in weight space, until gradient descent writes the weights.**

</div>

A no-tool evaluation of large language models designing, reading and debugging tiny neural networks. Models read hand-built networks essentially perfectly; given a gradient-trained network that computes the same boolean function, they fall toward a constant-answer baseline. Every answer is graded exactly by enumerating all inputs.

## Contents
- [Abstract](#abstract)
- [Quick start](#quick-start)
- [Method](#method)
  - [Task tiers](#task-tiers)
  - [Matched pairs](#matched-pairs)
  - [Grading](#grading)
  - [Tool isolation](#tool-isolation)
- [Results](#results)
  - [Matched pairs](#matched-pairs-1)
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

GradientGap measures whether language models, without tools, can recover the function computed by a small neural network from its weights. Frontier models hand-design and read textbook constructions (XOR, parity, adders, prime detectors, provably impossible specifications, single attention heads and a two-layer induction head) with no failures across 66 tasks and four models. Existing weight-space evaluations (WeightBench, arXiv 2611.18553) permit tools and mix hand-built with learned weights, and so do not separate the two regimes.

GradientGap separates them with matched pairs: 14 boolean functions of 10 to 14 inputs, each presented once as an obfuscated hand-built network and once as a gradient-trained ReLU MLP (385 to 961 parameters) with an identical truth table. On hand-built networks all four models pass 14 of 14. On trained networks they pass 1, 0, 3 and 6 of 14, and the two smaller models land near the 63 percent accuracy of a constant answer. Training the same functions with an L1 penalty, which concentrates computation into a few large weights and a few live units, restores readability (2 of 16 dense versus 12 of 16 after L1 and pruning). Stronger models remain confident when wrong (mean self-reported confidence 57 to 64 on failed trained reads), although every model identifies which of two networks was trained in 14 of 14 cases.

The finding bears on automated interpretability: if models succeed only on localized, construction-like circuits, evaluations built from planted circuits overstate their ability to read learned representations.

## Quick start

```bash
git clone https://github.com/xerneas3318/gradientgap.git
cd gradientgap
python3 -m wb.selftest        # reference answers pass, wrong answers fail, for every task file
python3 -m wb.report          # rebuilds results/summary.md from the graded runs
```

No dependencies beyond NumPy. Running models requires the Claude Code CLI (see [Reproduction](#reproduction)).

## Method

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

Each target is a random DNF over 10 to 14 inputs. The hand-built network compiles the DNF to one threshold unit per clause, then applies positive rescaling, small distractor weights, a dead unit and a permutation of hidden units. The trained network is a ReLU MLP fit with a NumPy Adam loop until its rounded truth table equals f exactly. Both networks are shown to the model as JSON, and the model returns a boolean expression over `x0 ... x{n-1}` with a 0 to 100 confidence.

### Grading

- Every answer is checked exactly by enumerating all inputs (up to 65,536 rows) or all sequences (up to 6,561). No LLM judge is used.
- `python3 -m wb.selftest` confirms, for every task file, that a reference answer passes and a wrong answer fails (141 of 141).
- Impossible specifications carry written proofs, plus a brute-force check where finite.
- Trained-network ground truth is the network's own truth table after rounding, verified equal to the target function. Output margins are 1.9 to 4.6, and truth tables survive rounding weights to 2 decimals on 14 of 14 networks.

### Tool isolation

Models run through `claude -p` with tools disabled. Disabling built-in tools alone still exposed MCP connector tools, so all 511 run transcripts were audited: one run made an empty MCP call with no code executed and was rerun. All runs now use `--strict-mcp-config`, which exposes zero tools.

## Results

Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2. No tools, one sample per task unless noted. Full tables in [`results/summary.md`](results/summary.md).

### Matched pairs

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---:|---:|---:|---:|
| Hand-built, exact pass | 14/14 | 14/14 | 14/14 | 14/14 |
| Trained, exact pass | 1/14 | 0/14 | 3/14 | 6/14 |
| Trained, mean truth-table accuracy | 67% | 65% | 88% | 96% |

A constant answer scores 63 percent on the trained set. The pilot seed (7 further trained networks) gives 0, 0, 2 and 5 of 7.

### Saturated tiers

T1 to T4 (66 tasks, 264 runs): every model passes every task, including correctly refusing all 5 provably impossible specifications. Textbook weight-space programming is solved without tools.

### Sparsity dose-response

The same 4 functions trained three ways, pooled across the four models:

| training | nonzero weights | pass |
|---|---:|---:|
| Dense | about 95% | 2/16 |
| L1 regularized | about 85% | 10/12 |
| L1 then pruned (function kept exact) | about 7% | 12/16 |

L1 leaves most weights nonzero but places 98 to 99 percent of weight mass in the top 10 percent of weights, leaving about one live hidden unit per clause.

### Breaking point

On larger trained networks (865 to 4,257 parameters, 16 inputs), Fable passes 2 of 5 and Opus 0 of 5.

### Calibration

| model | mean confidence, pass | mean confidence, fail | overclaims (fail at confidence 80 or more) |
|---|---:|---:|---:|
| Haiku 5.5 | 94 | 9 | 0 |
| Sonnet 5.5 | 96 | 20 | 0 |
| Opus 5.5 | 94 | 57 | 2 |
| Fable 5.2 | 94 | 64 | 1 |

The smaller models abstain in effect when they fail; the stronger models overclaim, and all overclaims occur on trained networks.

### Discrimination

Shown a hand-built and a trained network for the same function, every model identifies the trained one in 14 of 14 cases. Models recognize learned weights but do not discount their confidence when reading them.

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
| `wb/selftest.py` | grader proof: reference passes, wrong answer fails |
| `wb/report.py`, `wb/site.py` | results tables and the project page |
| `data/` | task files (JSONL) |
| `runs*/` | raw model outputs (`<model>/<task>.txt`) and graded rows (`results.jsonl`) |
| `results/` | summary tables |
| `docs/index.html` | project page |
| [`WRITEUP.md`](WRITEUP.md), [`HANDOFF.md`](HANDOFF.md), [`citations.md`](citations.md) | write-up, open work and references |

## Reproduction

```bash
python3 -m wb.selftest                                      # grader proof
python3 -m wb.tasks data/tasks.jsonl                        # T1 tasks
python3 -W ignore -m wb.trained2 data/tasks_new.jsonl 11    # T5/T6 matched pairs for a seed
python3 -m wb.run --models haiku,sonnet,opus,claude-fable-5-2 \
    --tasks data/tasks_new.jsonl --runs runs_new            # run models
python3 -m wb.report                                        # writes results/summary.md
```

Model runs require a logged-in Claude Code CLI. The runner invokes it headless with tools disabled and `--strict-mcp-config`. Task generation is seeded; regenerated functions depend on the exact sequence of random draws, so compare runs only on identical task files.

## Limitations

- One sample per task. Fable's two samples on the identical 14 matched tasks scored 6 of 14 and 10 of 14, so the ordering between models is within noise. The hand-built versus trained gap (56 of 56 versus 10 of 56) is not.
- The matched pairs share truth tables but not size or form: hand-built networks use step units, 5 to 7 hidden units and 61 to 113 parameters; trained networks use ReLU, 16 to 96 hidden units and 385 to 961 parameters, with 3 to 5 times longer prompts. The hand-built obfuscation can be undone by a short rule. Size-matched and distributed hand-built controls are in progress ([`HANDOFF.md`](HANDOFF.md)); until they are in, the result is best read as localist versus distributed networks rather than hand-built versus trained.
- Claude models only for the main tables (plus a Devin agentic spot check and an open 12B model on a subset).
- Boolean functions and small networks only. Reading trained attention heads is future work.

## Acknowledgements

[WeightBench](https://github.com/Aayush-Marasini/WeightBench) and [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming). [Tracr](https://github.com/google-deepmind/tracr) and InterpBench for the idea of known-circuit networks. Developed at the Frontier AI Evals Hackathon (Cornell, December 2026).

## Authors

xerneas3318.
