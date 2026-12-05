# GradientGap: presentation script

3 minutes. Demo at http://127.0.0.1:8765/ (start it with `cd ~/projects/frontier/demo && python3 -m http.server 8765 --bind 127.0.0.1`). Cues are in brackets.

---

**[Top of the page]**

People are starting to use AI to audit other AI. The idea is that you give a model another model's weights and ask it what that network actually does. That's called weight-space programming, and we built an eval to see how good models really are at it.

**[Weight heatmaps]**

So here's one rule, built three different ways. The one on the left was wired by hand, and it's just five neat units. The one in the middle is that same hand-built network, but we padded it out so it's exactly the same size as the trained one. And the one on the right was trained with gradient descent. All three compute exactly the same thing, and you can see the middle one and the right one look just as messy as each other.

**[Live comparison, Sonnet is selected]**

We give the model nothing but the weights, no tools, and ask it to write down the rule. Then we check its answer against every one of the 1,024 possible inputs. Here's what Sonnet did. On the hand-built version it got the rule exactly right, and it said it was 90 percent sure. On the trained version, which computes the same rule and is the same size, it got it wrong, and it only said it was 12 percent sure. So it knew it was guessing.

**[Optional: delete `x2 and` from the last clause, press Enter]**

And it was actually really close. If I take out this one extra piece, it passes.

**[Section 01]**

That pattern holds across all 14 rules we tested. Every model reads every hand-built network. Even when we pad them up to the trained size, they still get 50 and 53 out of 56. But on the trained networks, it drops to 10 out of 56, and the open-source models get zero. Only the very strongest models get through. GPT-6.2-Astra actually solved all 6 we gave it.

**[Section 03]**

What's interesting is where it breaks. The models can tell which inputs matter. If you give them four options, they pick the right formula every single time. They just can't write it out themselves. And when they do succeed, it's mostly because they plugged in inputs and did the math by hand, not because they understood the network.

**[Section 04]**

Giving them Python doesn't fix it either. If we let them use code but don't let them run the network, every model scores zero. If we do let them run it, they get everything right, but only because they test every input. That's not really reading the weights.

**[Section 05]**

We also came up with a new way to test writing weights. We give the model a network with random weights and ask it to change them as little as possible to compute a rule. We set the budget from a solution we know exists, so if a model just recalls a textbook circuit, it goes way over. Opus and Fable actually edit the weights they're given, while Sonnet usually gets the right answer by throwing them out and starting over.

**[Section 06]**

And every answer is checked exactly, on every possible input, so there's no AI judge anywhere in the grading.

**[Close]**

We were limited by time and compute, so we used small networks, one or two runs per task, and we hit usage limits on our strongest model. But the method scales really easily. Making the networks bigger is a one-line change, so as models get better, the eval can get harder with them. So that's GradientGap: models can read circuits that people build, but not the ones that training builds.

---

## Key numbers

- Hand-built 56/56. Padded twin 50/56. Trained 10/56 (Haiku 1, Sonnet 0, Opus 3, Fable 6 of 14).
- GPT-6.2 trained: Astra 6/6, Sol 4/6, Luna 0/6. Open models 0/14.
- Multiple choice: 14/14. Writing it: 0 to 3/14.
- Tools, no running the network: 0/14. Brute force: 14/14.
- NearInit: Opus and Fable 14/16, Sonnet 9/16, Haiku 5/16.
