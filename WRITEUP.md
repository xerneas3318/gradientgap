# GradientGap: write-up

**Tracks:** Open, Coding. **Team:** xerneas3318.

## The claim

Language models, with no tools, read neural networks that a person built, but not networks that training built, even when both compute the identical function at the identical size. Real models are trained, so an AI that is asked to inspect another model's weights is working in the regime where this evaluation finds it fails.

## Why it matters

Interpretability work is increasingly delegated to AI agents, and recent work claims frontier models can read and write weights directly. Existing weight-space evaluations do not compare hand-built and trained networks on the same function. [WeightBench](https://arxiv.org/abs/2611.18553)'s closest task (BEH-003) asks agents with Python, but no forward passes, to pick which of 11 candidate functions a trained 16-input MLP computes. [Ahmed](https://arxiv.org/abs/2611.08070) (arXiv 2611.08070) argues that no-tool reads of trained CNNs come from dataset priors rather than the weights. GradientGap tests that kind of claim directly: it asks for the exact function, grades it on every input, and pairs every trained network with a hand-built one.

## Headline result

14 boolean functions of 10 to 14 inputs. For each, four networks with an identical truth table. Exact passes out of 14, no tools:

| network | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---:|---:|---:|---:|
| Hand-built (one unit per clause) | 14 | 14 | 14 | 14 |
| Hand-built, padded to the trained net's size, depth, activation and prompt length | 11 | 11 | 14 | 14 |
| Hand-built, two-layer clause mix, size matched | 13 | 12 | 14 | 14 |
| Gradient-trained (385 to 961 parameters) | 1 | 0 | 3 | 6 |
| Gradient-trained, second sample | 0 | 0 | 2 | 10 |

Size, depth, activation and prompt length do not explain the gap. On trained networks the smaller models' accuracy (65 to 67 percent) is below a rule that uses only two inputs (73 percent) and a linear threshold fit to the truth table (76 percent). A decision tree needs a median of about 40 random labeled examples to match Haiku's reading of the weights, 33 for Sonnet, 220 for Opus and over 900 for Fable.

Open-weight models fail harder. GPT-OSS-120B and Qwen3-30B read the original hand-built networks (9 to 14 of 14) but pass 0 of 14 trained networks and lose the size-matched twins as well.

## Where the difficulty is

- **Models know which inputs matter.** Asked only which inputs a trained network depends on, Opus answers 14 of 14 and Sonnet 13 of 14, against 3 and 0 when asked for the formula.
- **The answer format is not the problem.** Allowing weighted-threshold atoms, which match what a ReLU unit computes, gives Opus 2 of 14 and Sonnet 0 of 14.
- **Successful reads are mostly arithmetic.** Of 22 passing trained-network transcripts, 18 found the formula by evaluating the network by hand on chosen inputs; only 4 read what the hidden units compute.
- **Computing with trained weights is easy.** On a 1,210-parameter digit classifier and small Pong policies, questions that need a few forward passes or one argmax are answered correctly for hand-built and trained weights alike. The gap appears when a model must recover the whole function.
- **Concentration helps.** Training the same functions with an L1 penalty, then pruning, raises passes from 2 of 16 (dense) to 12 of 16. This rests on 3 to 4 functions and is suggestive.

## With tools

Given a shell and Python but forbidden to run the network, Haiku, Sonnet and Opus pass 0 of 14 trained networks. With unrestricted tools every run passes by enumerating all inputs. Analysis tools do not substitute for reading. Rule compliance was checked against the commands each agent ran and reviewed by hand: Haiku and Sonnet never evaluated the network; Opus did in 3 of 14 runs, by hand-tracing one input, and disclosed all 3.

## Writing weights

Every model passes all 66 textbook tasks with no tools: XOR, parity, adders, primes, a 2x2 multiplier, ternary-weight constructions, 5 provably impossible specifications (correctly refused), attention heads and a two-layer induction head. NearInit, which requires editing given random weights within a distance budget, separates models: Opus and Fable 14 of 16, Sonnet 9, Haiku 5.

## Calibration

Mean self-reported confidence when wrong: Haiku 9, Sonnet 20, Opus 57, Fable 64. Opus is the clearest case of overconfidence. Fable's failures are mostly near misses (85 to 98 percent accuracy).

## Agentic spot check (Devin)

On 2 trained networks under a "run no code" rule, Devin reported running no code and its imperfect scores (98 and 66 percent) are consistent with that. On NearInit, 8 of its full-edit answers are bit-identical to the output of our published solver, `wb/nearinit.py`, while its report says no code was run. We treat its NearInit score as invalid and its report there as inaccurate. The public repository exposes solvers and truth tables to any agent with internet access.

## Why the grader can be trusted

- Every answer is checked exactly by enumerating all inputs (up to 65,536 rows) or all sequences (up to 6,561). No language model is used as a judge.
- `python3 -m wb.selftest` checks that a reference answer passes and a wrong answer fails for every task. Two NearInit tasks with no stored reference are reported as skipped.
- A red-team pass found one grader bug (a write answer with no "possible" verdict passed impossible specifications); it is fixed, and the old and new graders agree on all 335 affected saved answers.
- Trained-network output margins are 1.9 to 4.6 and every truth table survives rounding weights to 2 decimals.
- All runs use `--strict-mcp-config`, which exposes no tools.

## Limitations

- **Difficulty ceiling and scaling.** Because of time, API budget and model usage limits during the hackathon, the hardest tier we ran uses trained networks of up to about 4,300 parameters (16 inputs, two hidden layers), and GPT-6.2-Astra reads all 6 of the standard-size trained networks it was given but only 3 of the 5 larger ones (865 to 4,257 parameters), so difficulty already bites at the top of the range we ran. The eval is not tied to that size: trained networks, their hand-built twins and the exact grader are generated by code, so doubling or further increasing network size (more inputs, wider or deeper layers, more clauses) is a one-line change to `LADDERS` in `wb/trained2.py`, with grading still exact. Exhaustive grading stays cheap up to about 20 inputs (about one million rows).

- Every hand-built network, including both twins, keeps one first-layer unit per clause, and a short decoder still recovers the twins. Whether models can read a hand-built but genuinely distributed network is the next experiment.
- One or two samples per task for most tiers. A 5-task repeat check shows Opus flipping between pass and fail on 3 of 5 tasks, so orderings between the stronger models are within noise; the hand-built versus trained gap is not.
- Fable is missing from tools mode, the bigger networks and the follow-up questions because of an account usage limit.
- The system prompt says the model has no tools, which may discourage the smaller models from attempting the task.
- Boolean functions on small networks; the bigger-network tier asks only local questions.
