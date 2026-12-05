# GradientGap: presentation script

3 minutes. Demo at http://127.0.0.1:8765/ (start it with `cd ~/projects/frontier/demo && python3 -m http.server 8765 --bind 127.0.0.1`). Cues are in brackets.

---

**[Top of the page]**

AI is starting to audit other AI. You hand a model another model's weights and ask: what does this compute? That's weight-space programming, and we built an eval to measure how good models really are at it.

**[Weight heatmaps]**

Here's one rule, built three ways. On the left, a person wired it by hand: five neat units. In the middle, the same hand-built network padded to the trained one's exact size. On the right, a network trained with gradient descent. All three compute exactly the same rule, and the middle and right look equally messy.

**[Live comparison, Sonnet is selected]**

The model gets only the weights. No tools. It writes the rule, and we check it on all 1,024 inputs. Here's Sonnet. Hand-built twin: perfect, 90 percent confident. Trained network, same rule, same size: wrong, and only 12 percent confident.

**[Optional: delete `x2 and` from the last clause, press Enter]**

It was one piece away.

**[Section 01]**

Across 14 rules: every model reads all 14 hand-built networks. Padded to trained size, still 50 and 53 out of 56. Trained: 10 out of 56. Open models: zero. Only the strongest get through: GPT-6.2-Astra solved all 6 we gave it.

**[Section 03]**

They know which inputs matter. Given four options, they pick the right formula every time. But they can't write it. Even the successes are mostly hand arithmetic, not reading.

**[Section 04]**

Python doesn't help: forbid running the network and every model scores zero. Allow it and they brute-force every input. That's testing, not reading.

**[Section 05]**

We also built a new way to measure writing weights. Hand the model random weights, ask it to compute a rule while moving them as little as possible, with a budget set from a solution we proved exists. Recalled textbook circuits blow the budget. Opus and Fable edit; Sonnet gets the right answer by throwing the weights away and rebuilding.

**[Section 06]**

Every answer is graded exactly on every input. No AI judge.

**[Close]**

We were constrained by time and compute: small networks, one or two samples, and usage limits on our strongest model. But the method scales with a one-line change. Bigger networks, more inputs, more samples. As models get better, the eval gets harder with them. GradientGap: models read circuits people build, not the ones training builds.

---

## Key numbers

- Hand-built 56/56. Padded twin 50/56. Trained 10/56 (Haiku 1, Sonnet 0, Opus 3, Fable 6 of 14).
- GPT-6.2 trained: Astra 6/6, Sol 4/6, Luna 0/6. Open models 0/14.
- Multiple choice: 14/14. Writing it: 0 to 3/14.
- Tools, no running the network: 0/14. Brute force: 14/14.
- NearInit: Opus and Fable 14/16, Sonnet 9/16, Haiku 5/16.
