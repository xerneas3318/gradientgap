# GradientGap: presenter guide

A loose script for the 3-minute finalist pitch plus 2 minutes of Q&A, with the reason behind every beat. Don't read it word for word. Learn the beats, keep the numbers, and say it your way.

**Demo:** http://127.0.0.1:8765/ (scrolling page) or http://127.0.0.1:8765/slides.html (arrow keys).
**Start the server:** `cd ~/projects/frontier/demo && python3 -m http.server 8765 --bind 127.0.0.1`

---

## The idea in one breath

> We built an eval of how good models are at weight-space programming. They read networks people build almost perfectly (56/56), but mostly fail on networks training builds for the identical function at the identical size (10/56). Only the very strongest get through.

**Why it matters:** every AI system in use is trained; none are hand-built. Labs are starting to ask AI to inspect other AI by reading its weights. Our result says the easy, hand-built case tells you almost nothing about the case that actually matters.

---

## The 3-minute talk

Roughly 400 spoken words. Each beat has what to say, what to do on screen, and why it earns its place.

### Beat 1: the hook (0:00 to 0:20) | top of the page

**Say:**
"AI is starting to audit other AI. Instead of just watching what a model does, you hand another model its weights and ask: what does this thing actually compute? We wanted to know if that works. So we asked a simple question: can a model read weights that training wrote?"

**Do:** point at the red half of the headline.

**Why it matters:** it frames this as a safety and interpretability question, not a puzzle. Judges should hear early that the stakes are real.

### Beat 2: the setup (0:20 to 0:50) | weight heatmaps

**Say:**
"Here's one rule over ten inputs, built three ways. On the left, a person wired it by hand: five neat units, one per piece of the rule. In the middle, the exact same hand-built network, padded with filler until it matches the trained one in size, depth and format. On the right, a network trained with gradient descent. All three compute exactly the same rule. Notice the middle and the right look equally messy."

**Do:** point left, middle, right. Linger on the middle and right.

**Why it matters:** this is the controlled experiment in one picture. Same function, same size, same look. The only thing that differs is how the weights were produced. Everything after this rests on that.

### Beat 3: the live demo (0:50 to 1:30) | live comparison

**Say:**
"We give the model only the weights. No tools, no running the network. It has to write the rule down, and we check its answer on all 1,024 possible inputs. No AI judge.
Here's Sonnet. On the hand-built twin: perfect, and it's 90 percent sure. On the trained network, same rule, same size: wrong on 64 inputs, and it knows it, 12 percent sure. Haiku, same story."

**Do:** Sonnet is selected when the page loads. Click Haiku to show it repeats.

**Optional live move (10 seconds):** "Sonnet was one piece away." Delete `x2 and` from its last clause, press Enter, and it flips to PASS. "One wrong literal."

**Why it matters:** judges see the result happen, not a claim about it. The grading is visibly exact, and the confidence numbers show the models aren't confused about the task; they genuinely can't do it.

### Beat 4: the result at scale (1:30 to 2:05) | section 01

**Say:**
"Across 14 rules, every model reads all 14 hand-built networks. Pad them to the trained size and they still read 50 and 53 out of 56. Trained networks: 10 out of 56. Open-weight models: zero. Only the very strongest get through. GPT-6.2-Astra solved all 6 we gave it, and Fable about half."

**Do:** scroll to section 01. The first chart shows every model (Claude, GPT-6.2, open models) on padded twins and trained nets; the second shows the four Claude bars per model.

**Why it matters:** the padded twins kill the obvious objection, "trained nets are just bigger". And the spread between models (zero, a few, about half, all) shows this is a real capability frontier that separates models, which is exactly what a good eval should do.

### Beat 5: where it breaks (2:05 to 2:35) | section 03

**Say:**
"So what exactly fails? They know which inputs matter: Opus gets that 14 out of 14. Give them four candidate formulas and they pick the right one every time. But ask them to write the formula out and they collapse. Even the successes are mostly arithmetic: 18 of 22 came from plugging in inputs by hand, not from reading the network."

**Do:** scroll to the stat cards in section 03. The multiple-choice chart sits at the end of section 02 if you want to show it.

**Extra line if asked about GPT:** "Same pattern there: every GPT-6.2 model picks the right formula from four, 13 or 14 out of 14. Only Astra can also write it."

**Why it matters:** this explains why existing evals look better than reality. Multiple-choice weight-reading tests, like WeightBench's, measure recognition. Real interpretability needs production. Models can recognize the answer but not produce it.

### Beat 6: tools (2:35 to 2:50) | section 04

**Say:**
"And tools don't fix it. Give them Python but forbid running the network: zero out of fourteen. Let them run it and they get 14 out of 14, by brute-forcing every input. That's not reading. That's testing."

**Do:** point at the table.

**Why it matters:** it answers "why no tools?" before anyone asks. Brute force doesn't scale to real models with huge input spaces, so the question that matters is what a model can get from the weights themselves.

### Beat 7: trust and close (2:50 to 3:00) | section 06

**Say:**
"Every answer is graded exactly, on every input, with no AI judge, and every task ships with a passing and a failing reference answer. GradientGap: models read circuits people build, not the ones training builds."

**Do:** leave the GitHub link on screen.

**Why it matters:** the grader is the first thing evaluation judges attack. End on why they can trust the numbers.

**If you're running long:** skip section 02 and shorten beat 6 to one sentence.
**If a judge asks what's new beyond the gap:** go to section 05, NearInit.

---

## Deeper sections: use when asked or if you have time

### Section 02: worse than ignoring the weights

**Say:** "On trained networks, Haiku and Sonnet get about 65 percent of inputs right. A rule that looks at just two inputs, without reading the network at all, gets 73. Another way to put it: reading 385 weights is worth about 40 random examples to Haiku, and over 900 to Fable."

**Why it matters:** it turns "fails" into a measurement. The small models extract almost nothing from the weights, and the "worth k examples" number gives every model a single, comparable score.

### Section 02 extras: multiple choice and calibration charts

**Multiple-choice chart:** for each model, picking the right formula from 4 (high) against writing it (low), with the network-hidden controls. **Say:** "Recognizing is easy. Producing is the hard part."

**Calibration chart:** confidence when right against when wrong. **Say:** "Haiku and Sonnet know when they're guessing. Opus stays at about 57 percent confidence when it's wrong."

**Why it matters:** an AI auditor that is confidently wrong is worse than one that says "I don't know".

### Prompting: would a better prompt fix it?

**Say:** "We tried. Telling Opus how many clauses the rule has raises it from 3 to 8 out of 14. A worked example or a step-by-step instruction does nothing."

**Why it matters:** generic prompting doesn't close the gap; only giving away part of the answer helps. Part of what models can't extract from trained weights is the rule's basic structure.

### Section 05: NearInit, our new way to measure writing weights

**Say:** "Writing a textbook circuit from scratch can just be recall. So in NearInit we hand the model a network with random weights and say: edit this to compute the rule, but don't move the weights too far. We first solve every task ourselves to find how close a solution can be. The budget is a small multiple of that, so every task is provably solvable, and a recalled textbook circuit lands 4 to 23 times over budget. To pass, the model has to understand the random weights it was given and nudge them."

**Point at the dot plot:** "Each dot is one answer. Further right means the model moved the weights more. Opus and Fable cluster around one and a half times the minimum: they edit. Sonnet gets the right function on all 8 full edits, but half of them land way out at 4 to 8 times. Those orange dots are Sonnet throwing the weights away and rebuilding."

**Why it matters:** exact grading usually only says right or wrong. The budget adds a second, continuous axis, how far you moved the weights relative to a distance we proved is reachable. That separates editing from rebuilding even when both give the right answer, and it can't be gamed by recall. That's the novel measurement method in this project.

**Numbers:** Opus 14/16, Fable 14/16, Sonnet 9/16, Haiku 5/16. Budgets: 1.5 times the reachable minimum (tight), 3 times (loose), 2 times (readout-only and surgical).

### Section 03 details: bigger networks

**Say:** "We also built a 1,210-weight digit classifier and small Pong policies, hand-built and trained. Questions like 'what digit is this' or 'what does the paddle do here' pass for both. Those need only a few calculations."

**Why it matters:** it pins down the failure. Models can compute with trained weights; what they can't do is explain the whole function those weights implement.

### The honest limit (bottom of the page)

**Say:** "Every hand-built network we tested, even the padded twin, still uses one unit per piece of the rule. Whether models fail because of training itself or because the computation is spread out is our next experiment."

**Why it matters:** saying the limit yourself buys credibility. Judges trust a team that knows exactly where its claim stops.

---

## Q&A: question, answer, why the answer holds up

**"Aren't trained networks just bigger?"**
"No. We padded the hand-built networks to the trained network's exact size, depth, activation and prompt length. Models still read them, 50 and 53 out of 56, against 10 for trained."
*Holds up because:* it's a direct control, not an argument.

**"With Python you'd just test every input. Why no tools?"**
"Right, and that's testing, not reading. We ran it: with Python but no running the network, every model scores zero. With brute force, 14 of 14. Real networks have far too many inputs to brute-force, so we measure what a model gets from the weights themselves."
*Holds up because:* we have the tools-mode data, not just a rationale.

**"Isn't this expected? Everyone knows trained networks are hard to read."**
"People believe it, but nobody had measured it for models reading weights, and published work claims they can. Our multiple-choice tier shows why the claims look good: given four candidates, every model picks the right formula for all 14 trained networks. Asked to write it, they get 0 to 3. Multiple-choice evals overstate it."
*Holds up because:* it turns "expected" into a measured, surprising gap between recognizing and producing.

**"Is it gradient descent, or just that the computation is spread out?"**
"Honestly, we can't separate those yet. Every hand-built version uses one unit per clause. When training is pushed to concentrate the computation, with L1 and pruning, models read 12 of 16. That points to spread-out computation. A hand-built but spread-out network is the next experiment."
*Holds up because:* it's candid and points to evidence.

**"So GPT-6.2-Astra solves it. Is the eval saturated?"**
"No. That's 6 tasks, one sample, high effort, through Codex's own harness, and it's the single strongest model. Everything else fails most trained networks, and the eval separates them cleanly: Luna 0, Sol 4, Astra 6 out of 6; Sonnet 0, Opus 3, Fable 6 out of 14. We checked Astra's logs: no tool use, read-only empty sandbox."
*Holds up because:* a frontier eval should have a top model just getting through.

**"One sample per task. Is the ranking real?"**
"The gap between hand-built and trained is far outside noise. The ranking between the top models isn't: Fable scored 6 and then 10 out of 14 on the same tasks. So we report pooled numbers and ability scores with error bars."
*Holds up because:* we measured the noise instead of hiding it.

**"These are toy boolean functions."**
"Small on purpose: it's the only size where every answer can be checked exactly. On bigger digit and Pong networks, local questions pass, which tells us the failure is about explaining a whole function, not about trained weights being too big to compute with."
*Holds up because:* the bigger-network tier was built to answer exactly this.

**"What's new about how you measure writing?"**
"NearInit. Edit given random weights within a distance budget set from a solution we proved exists. Recall can't pass, and distance gives a continuous score: Opus and Fable edit at about 1.5 times the minimum, Sonnet rebuilds at 3.6 times."
*Holds up because:* the budget is anchored to a proven solution, so it's fair and ungameable.

**"How do you know the grader is right?"**
"It checks every answer on every input. Every task has a known-correct answer that must pass and a wrong one that must fail, checked automatically. A red-team pass found one grader bug; we fixed it and no published result changed."
*Holds up because:* it's verified, not asserted.

**"Would a better prompt fix it?"**
"Only if you give away part of the answer. Telling Opus the number of clauses takes it from 3 to 8 out of 14. A worked example or step-by-step instructions don't help."
*Holds up because:* we ran the prompt variants instead of guessing.

**"Why so small? Would bigger networks break the top models too?"**
"The ceiling was set by our time and usage limits, not the method: network size is a one-line change. Astra solving all 6 at this size says the next step is scaling up until the strongest model breaks too."
*Holds up because:* it turns the top model's success into the obvious next experiment.

**"How many tasks?"**
"369 tasks in all, every one graded exactly. The core is 138: 66 textbook, 14 hand-built, 14 trained, 28 size-matched twins and 16 NearInit."

**"Why is Sonnet worse than Haiku?"**
"They're both near zero on trained networks and not statistically different. Sonnet often gives up within 20 seconds at very low confidence."

---

## Numbers cheat sheet

- 14 rules, 10 to 14 inputs. Trained networks have 385 to 961 weights.
- Hand-built 56/56. Padded twin 50/56. Clause mix 53/56. Trained 10/56 (Haiku 1, Sonnet 0, Opus 3, Fable 6).
- Two runs pooled, trained: Haiku 1/28, Sonnet 0/28, Opus 5/28, Fable 16/28.
- GPT-6.2 via Codex, trained: Astra 6/6, Sol 4/6, Luna 0/6 (all 6/6 on padded twins). Open models: 0/14.
- Accuracy on trained: Haiku 67%, Sonnet 65%, Opus 88%, Fable 96%. Baselines that ignore the weights: 63% constant, 73% two-input rule, 76% linear.
- Worth: Haiku about 40 examples, Sonnet 33, Opus 220, Fable over 900.
- Which inputs matter: Opus 14/14, Sonnet 13/14, Haiku 1/14.
- Multiple choice (Haiku, Sonnet, Opus): 14/14 each. With the network hidden: 2 to 4 (random decoys), 6 to 8 (near-miss decoys).
- Multiple choice, GPT-6.2: Astra 14/14, Sol 14/14, Luna 13/14. GPT-OSS (20b and 120b): 6 to 9 of 14 with the network, 0 to 3 without, and still 0/14 on writing trained functions at every effort level.
- Tools: no running the network 0/14 each; anything allowed 14/14.
- Successful trained reads: 18 of 22 by hand arithmetic, 4 by reading units.
- Confidence when wrong: Haiku 9, Sonnet 20, Opus 57, Fable 64.
- NearInit: Opus 14/16, Fable 14/16, Sonnet 9/16, Haiku 5/16.
- Textbook tasks (XOR, adders, primes, attention heads, induction head, impossible specs): 66/66 for every model.
- Prompting (Opus, trained): clause-count hint 8/14, worked example 2/13, step-by-step 3/14, original 3/14.
- Tasks: 369 total; core 138.
- Models: Claude Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2; GPT-6.2 Astra, Sol, Luna; GPT-OSS-120B; Qwen3-30B.

## Say this, not that

| Don't say | Say instead | Why |
|---|---|---|
| "Gradient descent makes networks unreadable." | "Trained networks are unreadable to most models." | We haven't separated training from spread-out computation. |
| "No model can read trained weights." | "Most can't; only the strongest get through." | Astra 6/6, Fable 16/28. |
| "Stronger models overclaim." | "Opus stays confident when it's wrong." | Fable's misses are near misses. |
| "Fable beats Opus." | "The top models are within noise of each other." | Fable went 6 then 10 of 14 on the same tasks. |
| "Multiple choice gets it from the weights alone." | "The weights add 6 to 8 tasks over guessing." | Near-miss decoys reach 6 to 8 of 14 with the network hidden. |
| "Models can tell trained weights from hand-built." | (don't mention it) | That result was an artifact and was dropped. |

The charts label one model "GPT-6 Luna"; say "GPT-6.2 Luna", as in the tables.

Fable wasn't run in tools mode, on the bigger networks, on the follow-up questions or on multiple choice (usage limit). If asked: "Fable hit a usage limit; those rows are Haiku, Sonnet and Opus."

## Before you go on

1. Start the server and open http://127.0.0.1:8765/ in Chrome, full screen.
2. Dark mode is the default. If the projector washes it out, click "Light mode" at the top right.
3. The fonts come from Google Fonts; without internet the page still works.
4. Keep the GitHub repo open in a second tab.
5. Rehearse the Sonnet fix once: delete `x2 and ` from the last clause, press Enter, watch it pass.
6. Time yourself once. Beats 1 to 7 should land at 3:00.
