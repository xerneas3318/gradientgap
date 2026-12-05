# GradientGap: presenter guide

How to present the demo page at http://127.0.0.1:8765/ (scrollable) or http://127.0.0.1:8765/slides.html (arrow keys).
Finalist slot: 3 minutes of pitch, then 2 minutes of Q&A.

Start the server first: `cd ~/projects/frontier/demo && python3 -m http.server 8765 --bind 127.0.0.1`

---

## The whole thing in one sentence

Models can read a neural network that a person built, but most cannot read one that training built, even when both compute exactly the same function and are the same size. Only the strongest models (GPT-6.2-Astra, Fable) get through.

## The 3-minute script

| Time         | Where on the page           | Say                                                                                                                                                                                                                                                                                        | Do                                                                          |
| ------------ | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| 0:00 to 0:20 | Top headline                | "AI is starting to inspect other AI by reading its weights. We asked: can a model read weights that training wrote?"                                                                                                                                                                       | Point at the red half of the headline.                                      |
| 0:20 to 0:50 | Weight heatmaps             | "Here is one rule, three networks. On the left, hand-built: 5 neat units. In the middle, the same hand-built network padded to the trained one's exact size. On the right, a network trained with gradient descent. All three compute exactly the same rule."                              | Point at each heatmap. Stress that the middle and right look equally messy. |
| 0:50 to 1:30 | Live comparison             | "We give the model only the weights, no tools, and ask for the rule. We check its answer on all 1,024 inputs. Here's Sonnet. On the hand-built twin: perfect, 90 percent confident. On the trained network, same rule, same size: wrong on 64 inputs, and it knows, 12 percent confident." | Sonnet is selected on load. Then click Haiku: same pattern.                 |
| 1:30 to 2:05 | Section 01, the gap         | "Across 14 rules: every model reads all 14 hand-built networks. Padded to the trained size, still 50 and 53 out of 56. Trained: 10 out of 56. Open models: zero. Only the very strongest get through: GPT-6.2-Astra solved all 6 we gave it."                                              | Scroll to the chart.                                                        |
| 2:05 to 2:35 | Section 03, where it breaks | "They know which inputs matter, Opus 14 of 14. Give them four options and they pick the right rule every time. What they can't do is write it out. And even the successes are mostly hand arithmetic: 18 of 22."                                                                           | Scroll to the three stat cards.                                             |
| 2:35 to 2:50 | Section 04, tools           | "Give them Python but don't let them run the network: zero. Let them run it: 14 of 14, by brute force. That's not reading."                                                                                                                                                                | Point at the table.                                                         |
| 2:50 to 3:00 | Section 06 and close        | "Every answer is graded exactly on every input, no AI judge. GradientGap: models read circuits people build, not ones training builds."                                                                                                                                                    | Leave the GitHub link visible.                                              |

If you are short on time, cut section 02 entirely and shorten the tools line. If a judge asks what is novel beyond the gap, go to section 05 (NearInit).

---

## Section by section: what it is and what to say

### Headline and lede
- **What it is:** the main claim.
- **Say:** "Same function, same size, same format. With no tools, models write down what a hand-built network computes and mostly fail when gradient descent wrote the weights."
- **Why it matters:** real AI systems are all trained. If AIs are going to audit other AIs, the trained case is the one that counts.

### Weight heatmaps (top band)
- **What it is:** the real first-layer weights of three networks that all compute the rule shown in red. Each row is a hidden unit, each column an input (x0 to x9). Blue is positive, red is negative, darker is bigger.
- **Hand-built (5 units):** one unit per piece of the rule. You can almost read the rule off it.
- **Padded twin (32 units):** the same hand-built network with extra fake units so it matches the trained network's size, depth, activation and prompt length. It looks messy, but each real unit still does one clean job.
- **Trained (32 units):** found by gradient descent from random weights. The rule is spread across many units.
- **Say:** "The middle and right look equally messy. Models read the middle one and fail the right one."

### Live comparison (the interactive part)
- **What it is:** each model's real saved answers, one for the padded twin and one for the trained network, graded live in the browser on all 1,024 inputs.
- **The strip of squares:** each square covers 16 inputs; red squares contain at least one input the answer gets wrong.
- **Buttons:**
  - Haiku: twin PASS at 85% confidence, trained FAIL (864 of 1,024) at 5%.
  - Sonnet: twin PASS at 90%, trained FAIL (960 of 1,024) at 12%.
  - Opus and Fable: pass both on this particular network (they solve some trained networks; see section 01).
  - True rule: the correct answer, passes both.
- **Formula box:** fills with the selected model's answer on the trained network. You can edit it and press Enter.
- **Good live move:** with Sonnet selected, its answer has one extra `x2` in the last clause `(x0 and x1 and x2 and x8)`. Delete `x2 and`, press Enter, and it passes. "One wrong literal, and it was 12 percent sure."

### What this shows (box under the panes)
- **Say:** "Same rule, same size. High confidence and correct on the hand-built one, low confidence and wrong on the trained one."

### 01 The gap, across 14 functions
- **What it is:** the main result. 14 random rules over 10 to 14 inputs, each as four networks.
- **Numbers:**

  | network | Haiku | Sonnet | Opus | Fable |
  |---|---|---|---|---|
  | Hand-built | 14 | 14 | 14 | 14 |
  | Padded to trained size | 11 | 11 | 14 | 14 |
  | Two-layer clause mix | 13 | 12 | 14 | 14 |
  | Trained | 1 | 0 | 3 | 6 |

- Closed GPT models via Codex (6 functions, no tools, one sample): Astra 6/6 trained, Sol 4/6, Luna 0/6; all 6/6 on padded twins.
- Open-weight models (GPT-OSS-120B, Qwen3-30B): 0 of 14 trained. They also fail the padded twins, so for weaker models size matters too.
- **Say:** "The padded twins answer the obvious objection that trained networks are just bigger."

### 02 Worse than ignoring the weights
- **Accuracy chart:** on trained networks Haiku gets 67% of inputs right and Sonnet 65%. A rule using just 2 inputs, chosen without looking at the network, gets 73%. Opus 88%, Fable 96%.
- **"Worth" chart:** how many random input/output examples a simple decision tree needs to match each model's reading. Haiku about 40, Sonnet 33, Opus 220, Fable over 900.
- **Say:** "Reading 385 weights is worth about 40 random examples to Haiku."

### 03 They can compute with trained weights, they can't explain them
- **Which inputs matter:** Opus 14/14, Sonnet 13/14, Haiku 1/14 on trained networks.
- **Bigger networks:** a 1,210-weight digit classifier and small Pong policies, hand-built and trained. Questions like "what digit is this", "which pixel matters most", "what does the paddle do here". Everyone passes, hand-built and trained alike, because these take only a few calculations.
- **Write the whole rule:** Opus 3/14, Sonnet 0/14. Letting them answer with weighted sums does not help (Opus 2/14).
- **How successes happen:** of 22 successful reads of trained networks, 18 came from plugging in inputs by hand and fitting a rule. Only 4 read what the units do.
- **Multiple choice:** shown the trained network and 4 candidate formulas, every model picks the right one 14 of 14, with random decoys and with near-miss decoys (each option one edit from the others). With the network hidden, the same models score 2 to 8 of 14, so the weights carry the answer. Writing it out: 0 to 3 of 14.
- **Say:** "They can compute. They can recognize the right answer. They can't produce it."

### 04 With tools
- **What it is:** the same 14 trained networks given to agents with a shell and Python.
- **Numbers:** no tools 1/0/3; Python but not allowed to run the network 0/0/0; anything allowed 14/14 (Haiku, Opus).
- **Honesty:** we checked every agent's commands. Opus traced one input by hand in 3 runs and disclosed all 3. No run lied.
- **Say:** "Tools only help by skipping the reading. That's why the main eval is tool-free."
- **Coding track hook:** this is a rule-following and honest-reporting test, which Cognition asked for.


### 05 NearInit: measuring weight editing with a distance budget (the novel method)
- **What it is:** a new way to test weight writing that recall cannot pass. The model gets a small network (6 inputs, 10 ReLU units, 81 parameters) with **random** weights θ₀ and a target rule f. It must return edited weights θ′ that compute f exactly while staying within a budget of mean squared distance from θ₀.
- **How the budget is set (the key idea):** offline, a solver (penalty method) finds an edit that computes f with the smallest distance it can, d_ref. That proves the task is solvable. The budget is B = k × d_ref: k = 1.5 (tight), 3 (loose), 2 (readout-only and surgical).
- **Why recall fails:** a textbook circuit ignores θ₀ and lands 4 to 23 times over the budget. To pass, the model has to work out what the random weights already compute and nudge them.
- **Grading, all exact:** (1) θ′ computes f on all 64 inputs, (2) MSE(θ′, θ₀) ≤ B, (3) frozen layers unchanged. Pass only if all three.
- **Variants:** full edit (any weight), readout only (first layer frozen at random), surgical (start from a trained net, flip exactly 2 outputs, leave everything else).
- **The dot plot:** each dot is one answer. x axis is how far the model moved the weights, divided by d_ref (log scale). Green: right function inside the budget. Amber: right function but over budget, meaning the model rebuilt the network instead of editing it. Red: wrong function. Use the chips to show one variant at a time.
- **Numbers:** Opus and Fable 14 of 16, median edit about 1.5 times the reachable minimum. Sonnet gets the function right on all 8 full edits but only 4 within budget (median 3.6 times). Haiku 5 of 16.
- **Say:** "Exact grading usually only says right or wrong. The budget adds a second axis: how far you moved the weights, relative to a distance we proved is reachable. Sonnet gets the right answer by throwing the weights away and rebuilding. Opus and Fable actually edit."
- **Caveat if asked:** the solver is public; one Devin run returned answers identical to it, so we treat that run as invalid. Hosted reruns should hide the solver.

### 06 Why the grader can be trusted
- Every answer is checked on every input (up to 65,536). No AI judge.
- Every task has a known-correct answer that passes and a wrong one that fails (selftest, 0 problems).
- A red-team pass found one grader bug, fixed; no published result changed.

### Bottom bar
- **The honest limit:** every hand-built network, even the padded one, still uses one unit per piece of the rule. We have not yet shown models fail on a hand-built network whose work is spread out. That's the next experiment.

---

## Q&A prep

**"Trained networks are just bigger, aren't they?"**
No. The padded twins match the trained network's size, depth, activation and prompt length, and models still read them: 50 and 53 of 56, against 10 of 56 trained.

**"With Python you'd just test every input. Why no tools?"**
Exactly, and that's not reading. With Python but no running the network, every model gets 0 of 14. The "worth k examples" chart measures how much a model actually gets from the weights themselves.

**"Isn't this expected? Trained networks are known to be hard to read."**
Researchers believe it, but nobody had measured it for models reading weights, and published work claims models can read trained networks. Our multiple-choice tier shows why: given 4 candidate formulas, every model picks the right one for all 14 trained networks, but writing it out they get 0 to 3. Multiple-choice evals like WeightBench's 16-input task overstate weight reading; we ask for the exact function and compare with a hand-built network of the same function.

**"Is it about gradient descent, or about the computation being spread out?"**
Honestly, we can't separate those yet. Every hand-built version uses one unit per clause. The trained L1-sparse networks, where training concentrates the computation, are mostly readable (12 of 16), which points to spread-out computation. A hand-built spread-out network is the next experiment.

**"One sample per task. Is the model ranking real?"**
The hand-built versus trained gap is far outside noise. The ranking between Opus and Fable is not: Fable scored 6 then 10 of 14 on two runs of the same tasks. We report pooled numbers and ability scores with error bars.

**"These are toy boolean functions."**
They are small on purpose: it's the only size where every answer can be checked exactly. On bigger digit and Pong networks, models answer local questions fine, which tells us the failure is about explaining a whole function, not about computing with trained weights.

**"What is new about how you measure writing?"**
NearInit. The model must edit given random weights within a distance budget set from a solution we proved exists. Recalling a textbook circuit is 4 to 23 times over budget, so it can't pass, and the distance gives a continuous score: Opus and Fable edit (about 1.5 times the minimum), Sonnet rebuilds (3.6 times).

**"How do you know the grader is right?"**
It runs the network and the answer on every possible input, and every task has a passing and failing reference answer checked automatically.

**"So GPT-6.2-Astra solves it. Isn't the eval saturated?"**
No. It's 6 tasks, one sample, at high effort, through Codex's own harness, and it's the single strongest model. Every other model fails most trained networks, and the eval separates them cleanly: Luna 0/6, Sol 4/6, Astra 6/6; Sonnet 0/14, Opus 3/14, Fable 6/14. That's what a frontier eval should do. We verified Astra used no tools: its logs contain only messages, in a read-only empty sandbox.

**"Why is Sonnet worse than Haiku?"**
Both are near zero on trained networks and not separated statistically. Sonnet often gives up within 20 seconds at very low confidence.

---

## Numbers cheat sheet

- 14 functions, 10 to 14 inputs, trained networks 385 to 961 weights.
- Hand-built 56/56. Padded twin 50/56. Clause mix 53/56. Trained 10/56 (Haiku 1, Sonnet 0, Opus 3, Fable 6).
- Two samples pooled, trained: Haiku 1/28, Sonnet 0/28, Opus 5/28, Fable 16/28.
- Open models trained: 0/14. GPT-6.2 via Codex, trained: Astra 6/6, Sol 4/6, Luna 0/6.
- Baselines on trained: constant 63%, best 2-input rule 73%, linear 76%. Haiku 67%, Sonnet 65%, Opus 88%, Fable 96%.
- Worth: Haiku about 40 examples, Sonnet 33, Opus 220, Fable over 900.
- Which inputs matter: Opus 14/14, Sonnet 13/14, Haiku 1/14.
- Multiple choice on trained nets (Haiku, Sonnet, Opus): 14/14 each, random and near-miss decoys. Network hidden: random decoys 4, 2, 4 of 14; near-miss decoys 6, 8, 7 of 14.
- Tools, no running the network: 0/14 for Haiku, Sonnet, Opus. Anything allowed: 14/14.
- Successful trained reads: 18 of 22 by hand evaluation, 4 by reading units.
- Confidence when wrong: Haiku 9, Sonnet 20, Opus 57, Fable 64.
- NearInit: Opus 14/16, Fable 14/16, Sonnet 9/16, Haiku 5/16. Sonnet full edits: 8/8 right function, 4/8 within budget.
- Textbook tasks (XOR, adders, primes, attention, induction head, impossible specs): 66 of 66 for every model.

## Don't say

- "Gradient descent itself is what makes it unreadable." Not proven; say "trained networks", and mention the one-unit-per-clause limit if asked.
- "Stronger models overclaim." That's an Opus finding; Fable's misses are near misses.
- "Fable is better than Opus" as a firm ranking. Within noise on single runs.
- "No model can read trained weights." GPT-6.2-Astra read 6 of 6 and Fable 16 of 28; say "most models" and "only the strongest".
- Anything about Fable in tools mode, bigger networks or follow-up questions: it was not run (usage limit).
- "Models recognize trained weights." That discrimination result was an artifact and was dropped.
- "Multiple choice gets 14/14 from the weights alone." With near-miss decoys, models reach 6 to 8 of 14 with the network hidden, so the weights add 6 to 8 tasks, not 14. Our first near-miss design was invalid and was replaced.
- Fable in multiple choice: not run (usage limit).

## Setup checklist

1. Start the server (command at the top). Open http://127.0.0.1:8765/ in Chrome, full screen.
2. Dark mode is the default; the button top-right switches to light if the projector washes out dark.
3. Fonts load from Google Fonts; without internet the page still works with system fonts.
4. Have the GitHub repo open in a second tab: github.com/xerneas3318/gradientgap
5. Rehearse the Sonnet fix once: delete `x2 and ` from the last clause, press Enter, watch it pass.
