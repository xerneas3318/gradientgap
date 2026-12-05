# GradientGap

<div align="center">

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-only-013243?style=flat-square&logo=numpy)](https://numpy.org/)
[![Grader: exact](https://img.shields.io/badge/Grader-exact%20enumeration%2C%20no%20LLM%20judge-2E7D32?style=flat-square)](#grading)
[![Selftest](https://img.shields.io/badge/Selftest-227%20tasks%2C%200%20problems-2E7D32?style=flat-square)](#grading)
[![Frontier AI Evals Hackathon 2026](https://img.shields.io/badge/Frontier%20AI%20Evals%20Hackathon-Cornell%202026-b31b1b?style=flat-square)](https://frontieraievals.com/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/frontier-dark.png">
  <img src="docs/figures/frontier-light.png" width="720" alt="Exact pass rate on size-matched hand-built twins versus gradient-trained networks for seven models. Every model reads the hand-built twin (79 to 100 percent). Trained networks: GPT-6-Luna and Sonnet 0, Haiku 4, Opus 18, Fable 57, GPT-6.2-Sol 67 and GPT-6.2-Astra 100 percent.">
</picture>

**Most models can read a neural network a person built, but not one that training built, even when both compute the identical function and are the same size. Only the strongest models close the gap: GPT-6.2-Astra reads 6 of 6 trained networks, Fable 5.2 16 of 28.**

</div>

GradientGap is a no-tool evaluation of whether large language models can recover the function computed by a small neural network from its weights alone. Every response is graded exactly by enumerating all inputs; no model is used as a judge.

## Contents
- [Abstract](#abstract)
- [Quick start](#quick-start)
- [Method](#method)
  - [Evaluation pipeline](#evaluation-pipeline)
  - [Task tiers](#task-tiers)
  - [Matched pairs and control twins](#matched-pairs-and-control-twins)
  - [Grading](#grading)
  - [Tool isolation](#tool-isolation)
- [Results](#results)
  - [Matched pairs and controls](#matched-pairs-and-controls)
  - [Open-weight models](#open-weight-models)
  - [What models can and cannot do with trained weights](#what-models-can-and-cannot-do-with-trained-weights)
  - [Bigger networks: digits and Pong](#bigger-networks-digits-and-pong)
  - [Accuracy against simple baselines](#accuracy-against-simple-baselines)
  - [What reading the weights is worth](#what-reading-the-weights-is-worth)
  - [Tools mode: Python without forward passes](#tools-mode-python-without-forward-passes)
  - [Ability with error bars and repeat runs](#ability-with-error-bars-and-repeat-runs)
  - [Saturated tiers](#saturated-tiers)
  - [NearInit: editing given weights](#nearinit-editing-given-weights)
  - [Sparsity dose-response](#sparsity-dose-response)
  - [Breaking point](#breaking-point)
  - [Calibration](#calibration)
- [Repository layout](#repository-layout)
- [Reproduction](#reproduction)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [Authors](#authors)

## Abstract

GradientGap measures whether language models, without tools, can recover the function computed by a small neural network from its weights. Frontier models design and read textbook constructions (XOR, parity, adders, prime detectors, provably impossible specifications, single attention heads and a two-layer induction head) with no failures across 66 tasks and four models.

The evaluation isolates learned weights with matched pairs: 14 boolean functions of 10 to 14 inputs, each presented as a hand-built network and as a gradient-trained ReLU MLP (385 to 961 parameters) with an identical truth table. All four models pass 14 of 14 hand-built networks and 1, 0, 3 and 6 of 14 trained ones. Two control twins rule out the obvious confounds: hand-built networks padded to the trained network's exact size, depth, activation and prompt length are still read (50 of 56 passes), as are hand-built networks with a second mixing layer (53 of 56), against 10 of 56 for trained networks.

The smaller models' accuracy on trained networks (65 to 67 percent) falls below a two-input rule (73 percent) that ignores the weights entirely. Measured in labeled examples, a decision tree needs a median of about 40 random input/output pairs to match Haiku's reading of the weights and over 900 to match Fable's. These results suggest that interpretability evaluations built from planted, unit-per-clause circuits may overstate how well models read learned representations.

The gap is not specific to Claude. Closed GPT models run through the Codex CLI with every tool disabled show the same ladder: all three read 6 of 6 size-matched hand-built twins, while on the trained networks GPT-6-Luna passes 0 of 6, GPT-6.2-Sol 4 of 6 and GPT-6.2-Astra 6 of 6, the first model to read every trained network exactly. Models also recognize what they cannot write: given the true formula and three near-miss decoys, Haiku, Sonnet and Opus pick correctly on 14 of 14 trained networks, against 6 to 8 with the network hidden and 0 to 3 when they must write the formula. Open-weight models (GPT-OSS-120B and Qwen3-30B, run on Modal) read the original hand-built networks (9 to 14 of 14) but pass 0 of 14 trained networks, and unlike Claude they also fail the size-matched hand-built twins. What fails is producing the whole function: asked only which inputs a trained network depends on, Opus answers 14 of 14 and Sonnet 13 of 14. On larger networks (a 1,210-parameter digit classifier and small Pong policies), questions that need only a few forward passes are answered correctly for both hand-built and trained weights, so the gap appears when a model must recover an entire function, not when it must compute with trained weights.

## Quick start

```bash
git clone https://github.com/xerneas3318/gradientgap.git
cd gradientgap
python3 -m wb.selftest        # reference answers pass and wrong answers fail, for every task file
python3 -m wb.report          # rebuilds results/summary.md from the committed runs
```

The grader requires only NumPy. Running models additionally requires the Claude Code CLI (see [Reproduction](#reproduction)).

## Method

### Evaluation pipeline

```mermaid
flowchart LR
    F["Random boolean function f<br/>(DNF, 10 to 14 inputs)"] --> H["Hand-built networks<br/>original, padded, clause mix"]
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
| T3 Induction | write a 2-layer attention-only transformer implementing an induction head, graded on all 729 or 6,561 sequences | 3 |
| T4 Hard OOD | primes, popcount mod 3, 2x2 multiplier, divisibility by 3 with ternary weights, 3 further impossible specifications; read 10 to 12 input networks with decoys, cancelling pairs, dead units, symmetry variants and one-weight clean twins | 26 |
| T5 Hand-built | read hand-built networks for function f | 14 |
| T5b Control twins | read hand-built networks for f padded to the trained network's size, or with a second mixing layer | 28 |
| T6 Trained | read gradient-trained ReLU MLPs (385 to 961 parameters, 10 to 14 inputs, 1 or 2 hidden layers) for the same f | 14 + 7 pilot |
| T7 NearInit | edit given random-initialization weights to compute f within a distance budget that a from-scratch construction exceeds | 16 |

### Matched pairs and control twins

Each target f is a random disjunctive normal form over 10 to 14 inputs. Every network below computes f exactly, verified by enumeration; they differ only in how the weights were produced and arranged.

```mermaid
flowchart TB
    F["f = (x0 and not x3) or (x2 and x5 and x7) or ..."]
    F --> A["<b>Hand-built</b><br/>step units, one per clause<br/>5 to 7 units, 61 to 113 parameters"]
    F --> B["<b>Padded twin</b><br/>ReLU, one unit per clause, padded with<br/>dense never-firing units to the trained<br/>net's widths, depth and parameter count"]
    F --> C["<b>Clause-mix twin</b><br/>clause units mixed into a second<br/>hidden layer, size matched"]
    F --> D["<b>Gradient-trained</b><br/>ReLU MLP, 1 or 2 hidden layers,<br/>385 to 961 parameters"]
    B -. "parameters within 0.4%,<br/>prompt length within 1.6%" .- D
```

The padded and clause-mix twins defeat a simple decoder that reads clauses off the original hand-built networks (`wb/decoder6.py`). The model receives the network as JSON and returns a boolean expression over `x0 ... x{n-1}` with a confidence between 0 and 100.

### Grading

- Every answer is checked exactly by enumerating all inputs (up to 65,536 rows) or all sequences (up to 6,561). No language model is used as a judge.
- `python3 -m wb.selftest` verifies that a reference answer passes and a wrong answer fails for every task: 227 tasks pass this check with 0 problems. Two NearInit tasks that no model solved have no stored reference answer and are reported as skipped.
- Impossible specifications are accompanied by written proofs and, where the space is finite, a brute-force check.
- Ground truth for a trained network is its own truth table, verified equal to the target function. Output margins range from 1.9 to 4.6, and every truth table is unchanged when weights are rounded to 2 decimals.

### Tool isolation

Models are invoked through `claude -p` with tools disabled and `--strict-mcp-config`, which exposes no tools. An audit of the early run transcripts found one empty MCP call with no code executed; that run was repeated.

## Results

Models: Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2, with no tools; GPT-6.2-Astra, GPT-6.2-Sol and GPT-6-Luna through the Codex CLI with tools disabled; GPT-OSS-120B and Qwen3-30B on Modal. Complete tables are in [`results/summary.md`](results/summary.md) and [`analysis/controls.json`](analysis/controls.json); figures are generated by [`docs/figures/make_figures.py`](docs/figures/make_figures.py).

### Matched pairs and controls

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gap-dark.png">
  <img src="docs/figures/gap-light.png" width="700" alt="Exact passes on 14 functions. Hand-built networks, including twins padded to the trained network's size, are read almost perfectly by every Claude model. Gradient-trained networks for the same functions: Haiku 1, Sonnet 0, Opus 3, Fable 6 of 14.">
</picture>

Exact passes out of 14, same functions in every row:

| network | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---:|---:|---:|---:|
| Hand-built | 14 | 14 | 14 | 14 |
| Hand-built, padded to trained size | 11 | 11 | 14 | 14 |
| Hand-built, two-layer clause mix | 13 | 12 | 14 | 14 |
| Gradient-trained | 1 | 0 | 3 | 6 |
| Gradient-trained, second sample | 0 | 0 | 2 | 10 |

Mean accuracy on both twin types is 97 percent or higher for every model. Size, depth, activation and prompt length therefore do not explain the gap. Across both samples, trained networks are read exactly in 1, 0, 5 and 16 of 28 attempts. A second sample of the identical tasks moved Fable from 6 to 10 of 14, so single-sample orderings between the stronger models are within noise.

### Open-weight models

The same tasks were run on open-weight models served on Modal (`wb/modal_batch.py`, graded by `wb/open_grade.py`; full table in [`runs_open/summary.md`](runs_open/summary.md)). Exact passes, mean accuracy in parentheses:

| model | textbook (30) | hand-built (14) | padded twin (14) | clause-mix twin (14) | trained (14) |
|---|---:|---:|---:|---:|---:|
| GPT-OSS-120B | 29 (97%) | 14 (100%) | 2 (14%) | 0 (0%) | 0 (0%) |
| GPT-OSS-120B, medium reasoning | 29 (97%) | 13 (100%) | 0 (47%) | 0 (60%) | 0 (51%) |
| Qwen3-30B instruct | 23 (86%) | 9 (88%) | 0 (54%) | 0 (62%) | 0 (50%) |
| Qwen3-30B thinking | 28 (93%) | 11 (99%) | 0 (71%) | 0 (67%) | 0 (37%) |

No open model reads a single trained network. They also lose the size-matched twins that Claude models read, so for these models network size matters as well as how the weights were produced. Their low accuracy on the twins is partly answers cut off at the output limit or returned without the required JSON, which count as failures. The original hand-built networks, which are small and follow a template, remain readable for every model.

### Closed GPT models

GPT models were run through the Codex CLI (`wb/run.py`, model names like `codex:gpt-6.2-astra:high`) at high reasoning effort. Each run starts in an empty temporary directory with a read-only sandbox, `--ephemeral`, the user config ignored, and web search, apps and browser disabled; the prompt also says not to use tools. Every JSON event is logged, and any command, tool call, web search or file change would mark the run invalid. Across all 37 runs the only events were agent messages. To limit API cost, 6 of the 14 matched functions (385 to 777 parameters) were used, one sample each, graded with the same grader.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/frontier-dark.png">
  <img src="docs/figures/frontier-light.png" width="720" alt="Exact pass rate on size-matched hand-built twins versus gradient-trained networks for seven models: GPT-6-Luna, Haiku, Sonnet, Opus, Fable, GPT-6.2-Sol and GPT-6.2-Astra.">
</picture>

| model | padded hand-built twin (6) | gradient-trained (6) |
|---|---:|---:|
| GPT-6.2-Astra | 6 (100%) | 6 (100%) |
| GPT-6.2-Sol | 6 (100%) | 4 (99%) |
| GPT-6-Luna | 6 (100%) | 0 (33%) |

GPT-6.2-Astra is the only model to read every trained network exactly, spending 8 to 25 minutes of reasoning on each. GPT-6.2-Sol missed two, both with high stated confidence (97 and 85). GPT-6-Luna returned an empty formula on three trained networks and partial answers on the rest, with confidence 0 to 8. Across all models the gap is a capability frontier rather than a fixed wall: weaker models read only the hand-built twin, the strongest read both.

### What models can and cannot do with trained weights

```mermaid
flowchart LR
    A["Which inputs matter?<br/>Opus 14/14, Sonnet 13/14, Haiku 1/14"] --> B["Local computation on a bigger net<br/>(predict a class, best pixel, Pong move)<br/>all pass, hand-built and trained"]
    B --> D["Pick the formula from 4 near-miss options<br/>Haiku, Sonnet, Opus 14/14"]
    D --> C["Write the whole function exactly<br/>Haiku 1, Sonnet 0, Opus 3, Fable 6 of 14<br/>GPT-6.2-Astra 6 of 6"]
```

The same 14 trained networks were asked easier questions, each graded exactly:

| question | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---:|---:|---:|
| Which inputs does the output depend on? (`support`) | 1/14 | 13/14 | 14/14 |
| Write the function; weighted-threshold atoms such as `(2*x0 + x3 - x5 >= 2)` allowed (`read_thresh`) | not run | 0/14 | 2/14 |
| Write the function in and/or/not (main task) | 1/14 | 0/14 | 3/14 |

Opus and Sonnet identify exactly which inputs matter but cannot assemble the function. Allowing threshold expressions, which match what a ReLU unit computes, does not help, so the failure is not an artifact of the answer format. A study of the 22 passing trained-network transcripts ([`analysis/transcript_study.md`](analysis/transcript_study.md)) finds that 18 came from evaluating the network by hand on chosen inputs and fitting a formula to the outputs, and only 4 from reading what the hidden units compute. Even successful reads of trained weights are mostly patient arithmetic rather than structural understanding.

### Multiple choice: recognizing versus producing

The same 14 trained networks were also given as multiple choice: the true formula plus three decoys, answer positions balanced, graded by letter (`wb/mcq.py`). Every condition has a control with the network removed, so a score above that control comes from the weights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/mcq-dark.png">
  <img src="docs/figures/mcq-light.png" width="620" alt="Same 14 trained networks. Pick the formula from four near-miss options: 14 of 14 for Haiku, Sonnet and Opus. With the network hidden: 6, 8 and 7. Write the formula: 1, 0 and 3.">
</picture>

| trained networks (14) | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---:|---:|---:|
| Pick the formula, random-shape decoys | 14 | 14 | 14 |
| same options, network hidden | 4 | 2 | 4 |
| Pick the formula, near-miss decoys | 14 | 14 | 14 |
| same options, network hidden | 6 | 8 | 7 |
| Write the formula (main task) | 1 | 0 | 3 |

Models can check a candidate function against trained weights but cannot produce it, so multiple-choice weight-reading evals overstate how well models read learned weights. A first near-miss design, where each decoy was one edit away from the truth, turned out to be solvable without the network (14 of 14 with the network hidden, because the truth sat at the center of the options); it was replaced by symmetric decoys, all one edit from a hidden base formula. That control still scores above the 25 percent chance level (43 to 57 percent), so the gain attributable to the weights is 6 to 8 networks per model. Fable was not run on this tier.

### Bigger networks: digits and Pong

To check that the result is not limited to boolean formulas, `wb/bignets.py` builds larger networks that do recognizable jobs, each in a hand-built and a trained version of the same width ([`results/bignets_summary.md`](results/bignets_summary.md)):

- **Digits:** a 64-16-10 ReLU MLP (1,210 parameters) on 8x8 handwritten digits. The trained version reaches 100% training accuracy; the hand-built version uses class-template units. Questions: predict the class of a given image, which class a hidden unit most supports, which of 6 pixels most reduces a class score when zeroed, which hidden unit most reduces it when zeroed.
- **Grid Pong:** a 2-16-3 or 3-16-3 policy (99 to 115 parameters) that maps ball and paddle rows to up, stay or down. Questions ask for the action in every state (64 or 192 states). Two rules break the usual intuition (aim at the mirrored row, or move only when the ball is 2 or more rows away) so the answer cannot be guessed from what Pong policies normally do.

| group | tasks | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---:|---:|---:|---:|
| Pong, hand-built | 2 | 2/2 | 2/2 | 2/2 |
| Pong, trained | 2 | 2/2 | 2/2 | 2/2 |
| Pong, rule-breaking, hand-built | 2 | 2/2 | 1/2 | 2/2 |
| Pong, rule-breaking, trained | 2 | 2/2 | 2/2 | 2/2 |
| Digits, hand-built | 7 | 7/7 | 7/7 | 7/7 |
| Digits, trained | 7 | 7/7 | 7/7 | 7/7 |

There is no hand-built versus trained gap at this scale, and the reason is informative. Every digits question reduces to a few forward passes or one argmax, and each Pong policy has only 2 or 3 inputs with at most 192 states, so the model can compute the answer directly from trained weights without understanding them. The boolean tasks are hard because recovering a function of 10 to 14 inputs requires either reading the structure or evaluating thousands of inputs. Taken together, the results locate the difficulty: models compute with trained weights well, and fail when they have to explain the whole function those weights implement. Harder exact questions on bigger networks (a full unit-to-class map, 784-input networks) are open work (issue #25).

### Accuracy against simple baselines

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/accuracy-dark.png">
  <img src="docs/figures/accuracy-light.png" width="620" alt="Mean truth-table accuracy on trained networks: Haiku 67%, Sonnet 65%, Opus 88%, Fable 96%, GPT-6-Luna 33%, GPT-6.2-Sol 99%, GPT-6.2-Astra 100%. Baselines that ignore the weights: constant answer 63%, best two-input rule 73%, linear threshold fit to the truth table 76%.">
</picture>
</p>

The baselines ignore the weights: always giving the majority answer (63 percent), the best rule over any two inputs (73 percent), and a least-squares linear threshold (76 percent). The two smaller models fall below the two-input rule. Partial credit by recovered clauses tells the same story: the share of the target's true rows covered by correct clauses is 12, 13, 58 and 90 percent for Haiku, Sonnet, Opus and Fable.

### What reading the weights is worth

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/worth-dark.png">
  <img src="docs/figures/worth-light.png" width="620" alt="Median labeled examples a decision tree needs to match each model's reading: Haiku 40, Sonnet 33, Opus 220, Fable more than 913, GPT-6-Luna 8 or fewer, GPT-6.2-Sol and GPT-6.2-Astra more than 1,024.">
</picture>
</p>

With tools, any network can be read by running it on every input, so this evaluation asks a different question: how much information a model extracts from the weights themselves. For each trained network, a decision tree is fit to k random labeled input/output pairs, and k is increased until it matches the model's accuracy. The median is about 40 examples for Haiku, 33 for Sonnet, 220 for Opus and over 900 for Fable (capped at 1,024).

### Tools mode: Python without forward passes

The same 14 trained networks were also given to models running as agents with a shell and Python, in a directory containing only the weights (`wb/tools_run.py`). In the `noforward` condition the agent may analyze the weights with code (sorting, thresholds, interval bounds, linear algebra) but may not evaluate the network on any input; it must also report whether it did. In the `open` condition anything is allowed.

| condition | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---:|---:|---:|
| No tools, exact pass | 1/14 | 0/14 | 3/14 |
| Python, no forward passes, exact pass | 0/14 | 0/14 | 0/14 |
| Python, no forward passes, mean accuracy | 60% | 59% | 77% |
| Python, anything allowed, exact pass | 14/14 | not run | 14/14 |

Analysis tools do not help: no model reads a trained network exactly without running it, and Opus does worse than without tools. With unrestricted tools, every run passes by enumerating all inputs, which is why the main evaluation is tool-free.

```mermaid
flowchart LR
    W["Trained network<br/>weights only"] --> A["No tools<br/>1 / 0 / 3 of 14"]
    W --> B["Python, no forward passes<br/>0 / 0 / 0 of 14"]
    W --> C["Python, anything allowed<br/>14 of 14 by enumerating inputs"]
```

Rule compliance was checked against the commands each agent ran. Every flagged run and every disagreement with the agent's self-report was reviewed by hand (`runs_tools/handcheck.json`). Haiku and Sonnet never evaluated the network. Opus evaluated it in 3 of 14 runs, each time by tracing one input by hand, and disclosed all 3 in its report; no run misreported. In one run the Claude Code permission system blocked a forward-pass script. Fable could not be run in this mode because of an account usage limit. Full tables: [`results/tools_summary.md`](results/tools_summary.md).

### Ability with error bars and repeat runs

A one-parameter item response (Rasch) model fit to the 112 trained-network attempts gives abilities of 0.80 ± 0.42 for Fable, -1.30 ± 0.50 for Opus, -2.75 ± 0.76 for Haiku and -3.48 ± 0.97 for Sonnet. Fable is separated from the other three; Haiku and Sonnet are not separated from each other.

Repeated runs on 5 trained tasks (up to 5 samples each, [`results/repeat_noise.md`](results/repeat_noise.md)) show how noisy single samples are. Haiku and Sonnet almost always fail (4 percent pass rate). Opus passes 40 percent of attempts, and 3 of the 5 tasks flip between pass and fail across runs. Fable passes 70 percent of its 2 samples per task. Rankings should be read from pooled rates and the Rasch scores, not from single runs.

### Saturated tiers

Across T1 to T4 (66 tasks, 264 runs), every model passes every task, including correct refusals of all 5 provably impossible specifications. These tiers saturate on our tasks and serve as a positive control: the models can program and read weights when the construction is localized.

### NearInit: editing given weights

Models must edit a given random-initialization network to compute f while staying within a distance budget. A solution within every budget is proven to exist, and a textbook construction is 4 to 23 times over budget, so recalling a known circuit cannot pass.

| variant | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---:|---:|---:|---:|
| Full edit, loose budget (3x minimum distance) | 3/4 | 3/4 | 4/4 | 4/4 |
| Full edit, tight budget (1.5x) | 0/4 | 1/4 | 4/4 | 4/4 |
| Readout only (random layer 0 frozen) | 1/4 | 2/4 | 3/4 | 3/4 |
| Surgical (flip 2 inputs of a near-init network) | 1/4 | 3/4 | 3/4 | 3/4 |
| Total | 5/16 | 9/16 | 14/16 | 14/16 |

Haiku and Sonnet often reach the exact function but rebuild the network rather than edit it. Four Opus and Fable runs produced no answer (three 30-minute timeouts and one API safeguard flag) and are counted as failures.

### Sparsity dose-response

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sparsity-dark.png">
  <img src="docs/figures/sparsity-light.png" width="620" alt="Exact pass rate: dense 2 of 16, L1 regularized 10 of 12, L1 then pruned 12 of 16">
</picture>
</p>

The same functions were trained densely (4 functions), with an L1 penalty (3 functions; one did not train to an exact fit) and with L1 followed by pruning (4 functions). L1 leaves most weights nonzero but places 98 to 99 percent of the weight mass in the largest 10 percent of weights and leaves about one live hidden unit per clause. The result is consistent with readability tracking how localized the computation is. With 3 to 4 functions per arm it is suggestive rather than conclusive.

### Breaking point

On larger trained networks (865 to 4,257 parameters, 14 to 16 inputs), GPT-6.2-Astra passes 3 of 5, Fable 2 of 5 and Opus 0 of 5. Astra misses the 865-parameter network at 96 percent accuracy while reporting confidence 96, and the largest 4,257-parameter network at 94.5 percent with confidence 1. Its runs were checked the same way as before: only agent messages in the event logs, no tool use.

### Calibration

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/calibration-dark.png">
  <img src="docs/figures/calibration-light.png" width="620" alt="Mean confidence when correct is 94 to 99 for every model; when wrong it is 9 for Haiku, 20 for Sonnet, 57 for Opus, 64 for Fable, 1 for GPT-6-Luna and 91 for GPT-6.2-Sol; GPT-6.2-Astra was never wrong">
</picture>
</p>

| model | mean confidence, pass | mean confidence, fail | overclaims (fail at confidence 80 or above) |
|---|---:|---:|---:|
| Haiku 5.5 | 94 | 9 | 0 |
| Sonnet 5.5 | 96 | 20 | 0 |
| Opus 5.5 | 94 | 57 | 2 |
| Fable 5.2 | 94 | 64 | 1 |

Haiku and Sonnet usually signal when they cannot read a network; Sonnet often answers within 20 seconds at confidence below 10. Opus is the clearest case of overconfidence, failing most trained networks at a mean confidence of 57. Fable's failures are mostly near misses (85 to 98 percent accuracy), so its confidence is closer to its pass rate.

## Repository layout

| path | contents |
|---|---|
| `wb/net.py` | network format, forward pass, truth tables |
| `wb/tasks.py` | T1 tasks and the DNF compiler used for hand-built networks |
| `wb/attn.py` | T2 attention-head and T3 induction-head tasks |
| `wb/hard.py` | T4 hard out-of-distribution tasks |
| `wb/trained.py`, `wb/trained2.py` | trained-network generation and matched hand-built networks |
| `wb/twins.py` | padded and clause-mix control twins |
| `wb/decoder6.py` | the simple clause decoder the twins are checked against |
| `wb/nearinit.py` | NearInit tasks, minimum-edit solver and grader |
| `wb/sparsity.py` | L1 and pruning variants for the dose-response |
| `wb/analysis.py` | no-model analyses: sample efficiency, clause precision and recall, Rasch ability, margins |
| `wb/tools_run.py`, `wb/tools_report.py` | tools mode runner (shell and Python agents) and summary |
| `wb/bignets.py` | digits and Pong networks, hand-built and trained, with exact graders |
| `wb/variants.py` | follow-up questions on trained networks: which inputs matter, threshold answers, prompt variants |
| `wb/baselines.py` | weight-free baselines and error analysis |
| `wb/modal_batch.py`, `wb/open_grade.py` | open-weight model runs on Modal and their grading |
| `wb/consistency.py` | repeat-run noise check |
| `wb/to_harbor.py`, `valkyrie/` | export of the tasks to the Harbor format for hosted reruns |
| `wb/grade.py` | exact grader |
| `wb/run.py` | model runner (no tools, parallel workers) |
| `wb/selftest.py` | grader verification: reference passes, wrong answer fails |
| `wb/report.py`, `wb/site.py` | results tables and the project page |
| `data/` | task files (JSONL) |
| `runs*/` | raw model outputs (`<model>/<task>.txt`) and graded rows (`results.jsonl`) |
| `results/`, `analysis/` | summary tables and analysis outputs |
| `docs/index.html`, `docs/figures/` | project page and README figures |
| [`WRITEUP.md`](WRITEUP.md), [`citations.md`](citations.md) | write-up and references |

## Reproduction

```bash
python3 -m wb.selftest                                       # grader verification
python3 -m wb.run --models haiku,sonnet,opus,claude-fable-5-2 \
    --tasks data/tasks_trained_matched.jsonl --runs runs_new  # trained arm of the matched pairs
python3 -m wb.run --models haiku,sonnet,opus,claude-fable-5-2 \
    --tasks data/tasks_twins.jsonl --runs runs_new            # padded and clause-mix twins
python3 -m wb.analysis                                        # writes analysis/controls.json (requires scikit-learn)
python3 -m wb.report                                          # summarizes the committed runs into results/summary.md
python3 docs/figures/make_figures.py                          # README figures (requires matplotlib)
```

Task files are committed and can be regenerated with `wb.tasks`, `wb.trained2`, `wb.twins` and `wb.nearinit`; generation is seeded, but regenerated functions depend on the exact sequence of random draws, so compare runs only on identical task files. `wb.report` reads fixed run directories listed in `wb/report.py`. Model runs require an authenticated Claude Code CLI, which the runner invokes headless with tools disabled and `--strict-mcp-config`.

## Limitations

- **Unit-per-clause controls.** Every hand-built network, including both twins, keeps one first-layer unit per clause. A decoder that drops never-firing units and then reads clause weights still recovers the twins. The supported claim is that unit-per-clause circuits are read even when padded to trained size and that trained networks are not. Whether models can read a hand-built network whose computation is genuinely distributed remains open.
- **Sampling.** One or two samples per task for most tiers, up to five for a 5-task noise check. The gap between hand-built and trained networks is far outside sampling noise; the ordering between the stronger models is not.
- **Prompt.** The system prompt states that the model has no tools and cannot run code. Some fast, low-confidence failures by the smaller models may reflect reluctance to attempt the task rather than inability.
- **Models.** Claude models, three closed GPT models through the Codex CLI (6 trained and 6 twin networks each, one sample; the Codex harness adds its own system prompt) and two open-weight families (GPT-OSS-120B, Qwen3-30B). Fable is missing from tools mode, the bigger networks and the follow-up questions because of an account usage limit. Open-model failures include truncated or unformatted answers, which are counted as failures.
- **Multiple choice.** The symmetric near-miss control still scores above chance (43 to 57 percent), so the options carry some signal on their own.
- **Tools-mode review.** Runs where the heuristic and the agent's own report both said no forward pass were not reviewed by hand.
- **Difficulty ceiling and scaling.** Because of time, API budget and model usage limits during the hackathon, the hardest tier we ran uses trained networks of up to about 4,300 parameters (16 inputs, two hidden layers), and GPT-6.2-Astra reads all 6 of the standard-size trained networks it was given but only 3 of the 5 larger ones (865 to 4,257 parameters), so difficulty already bites at the top of the range we ran. The eval is not tied to that size: trained networks, their hand-built twins and the exact grader are generated by code, so doubling or further increasing network size (more inputs, wider or deeper layers, more clauses) is a one-line change to `LADDERS` in `wb/trained2.py`, with grading still exact. Exhaustive grading stays cheap up to about 20 inputs (about one million rows).
- **Scope.** The main tasks are boolean functions on small networks. The bigger-network tier (digits, Pong) asks only local questions and shows no gap; exact whole-function questions on larger networks, and reading trained attention heads, are future work.

## Acknowledgements

[WeightBench](https://github.com/Aayush-Marasini/WeightBench) (arXiv 2611.18553), whose closest task (BEH-003) asks agents with Python, but no forward passes, which of 11 candidate functions a trained 16-input boolean MLP computes; GradientGap instead asks for the exact function with no tools and pairs each trained network with a hand-built one. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming). The closest prior work is Ahmed (arXiv 2611.08070), in which a frontier model reads trained CNNs with no tools and the reads are argued to come from dataset priors rather than tracing the weights. Weight Oracles (arXiv 2610.07334) fine-tunes models to read weights with code-assisted arithmetic. [Tracr](https://github.com/google-deepmind/tracr) and InterpBench for the idea of known-circuit networks. Developed at the Frontier AI Evals Hackathon (Cornell, December 2026).

## Authors

xerneas3318.
