# Handoff: confound check before more training

Status as of Dec 5, 2026, afternoon. Do this before any more training runs or write-up changes. The result decides how the project is framed.

## Why

Four outside critiques (hostile interp reviewer, lateral ideas, cross-domain methods, simulated judge) found a confound in the matched pairs. The main one is confirmed in code.

### The hand-built arm is easy to decode

`compile_dnf` (`wb/tasks.py:105`) builds a step net with one unit per clause. Literal weights are +/-c, distractors are at most 0.15c, and the dead unit has bias -50. A 6-line decoder recovers the exact function on 19 of 19 hand-built nets:

1. Skip units with bias < -20.
2. Keep weights with |w| > 0.5 * max|row|.
3. Use the sign for polarity and OR the clauses.

So "14/14 hand-built" mostly measures following a fixed template.

### The two arms differ in more than provenance

| | Hand-built | Trained |
|---|---|---|
| Activation | step | ReLU |
| Hidden units | 5 to 7 | 16 to 96 |
| Parameters | 61 to 113 | 385 to 961 |
| Distinct weight values | 25 to 34 | 315 to 724 |
| Prompt length | 1.3k to 1.6k chars | 3.8k to 8.1k chars |

### Our own data points away from "gradient descent is the problem"

- L1 nets keep 98 to 99% of |W| in the top 10% of weights and have about 5 to 7 live hidden units, roughly one per clause. They are gradient-trained and models read them (10/12).
- Top-10% weight concentration is about the same for hand-built (0.36) and dense trained (0.34) nets, yet they pass 87% vs 35%.
- Log parameter count is the best single predictor of failure (r = -0.50).

The defensible claim may be "models read localist (one unit per clause) nets and fail on distributed ones", not "models fail on learned weights".

### Noise

With one sample per task, Fable's two samples on the identical 14 matched tasks scored 6/14 and 10/14. (Note: `runs/trained2` and `runs/ladder` are not the same tasks; regenerating seed 11 changed the functions, so do not compare them.) The overall gap (56/56 vs 10/56) is safe. The model ranking (Opus vs Fable) and the 4-function sparsity table are not.

## Task 1 (first): two control twins

For each of the 14 functions in `data/tasks_trained_matched.jsonl` (same functions and seeds), build two new twins.

### A. Padded localist twin

Tests size, activation and prompt length.

- Compile the DNF to ReLU instead of step.
- Pad to match the trained twin's width, depth and parameter count.
- Round to 3 decimals. Prompt length within about 15% of the trained twin.
- Padding units must not be trivially dead: dense random weights, with a bias that keeps them below 0 on every binary input. No bias = -50 tell.
- Scramble scale and order as before.

### B. Distributed hand-built twin

Tests whether distributed computation is the cause.

- Same size and precision matching as A.
- No single unit equals a clause. One option: a dense non-negative mix of clause units into a second hidden layer, so each unit fires when any clause in its random support fires.
- Any construction is fine if it is exact and not unit-per-clause.

### Acceptance checks for every twin

- Truth table equals f on all inputs, checked by enumeration.
- Parameter count, depth and prompt length within about 15% of the trained twin.
- The 6-line decoder above fails on it.
- A reference-pass / wrong-fail case is added to `wb.selftest`.

### Run and report

Run both twins on haiku, sonnet, opus and fable with the same runner, zero tools and `--strict-mcp-config` (112 runs). Fill in:

| | Haiku | Sonnet | Opus | Fable |
|---|---|---|---|---|
| Hand-built (old) | | | | |
| Padded localist | | | | |
| Distributed hand-built | | | | |
| Trained | | | | |

How to read it:

- Padded and distributed both pass: "learned weights are uniquely hard" survives.
- Padded passes, distributed fails: retitle to "models read localist circuits, not distributed ones". Still a strong result.
- Padded fails: the gap is size or activation. We need to know now.

## Task 2: no model runs (do while twins run)

- **Sample-efficiency baseline.** For each trained task, the accuracy a decision tree or logic minimizer reaches from k random labeled rows, k = 8 to 1024. Lets us state each model's weight reading as "worth k* examples". This also answers the judge question "with Python you would just enumerate inputs, why does no-tools matter?"
- **Re-score existing answers.**
  - Term-level precision and recall: an answer term counts only if it implies f, checked by enumeration. A constant answer scores 0, so this should separate Haiku from Sonnet.
  - Rasch/IRT ability score per model with a standard error, from the existing pass matrix.
- **Record for the write-up.**
  - Trained-net output margins are 1.9 to 4.6, and truth tables survive 2-decimal rounding on 14/14 nets (1 decimal on 13/14).
  - `runs/discrim`: every model identifies the trained net 14/14.

## Later (not now)

- Non-Claude models.
- Write-up and video edits. Proposed framing once Task 1 is in: "interp-agent evals test the wrong regime. Every model aces planted circuits; on distributed nets the best model fails and is still about 64% sure." Calibration and the discrimination result become the second beat.
- Candidate new tier, Backdoor Hunt: a trained net disobeys its spec on exactly one input, and the model names that input. `nearinit.py` surgical mode already does the edit.
- Other ideas from the critiques: a sparsity-level staircase (threshold per model), single-unit lesion questions, test-retest with 3 samples on 5 items.

## Don't

- Change the existing headline numbers.
- Use the Devin key for this.
