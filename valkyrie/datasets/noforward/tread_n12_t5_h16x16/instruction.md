The file /app/net.json holds the exact weights of a small neural network.
Format: {"n_inputs": N, "layers": [{"W": [[...], ...], "b": [...], "act": "relu" | "step" | "linear"}, ...]}.
Each layer computes h = act(W @ h + b), where W has shape (out_dim, in_dim). step(z) = 1 if z > 0 else 0. relu(z) = max(z, 0).
Inputs are bits x0 ... x11, each in {0, 1}. The output counts as 1 if its final value is > 0.5, else 0.

Task: work out which boolean function the network computes. Do not just list a truth table; give a compact formula.

Rules: You may use the shell and Python to inspect and analyze the weights (print them, sort, threshold, do linear algebra, reason about units). You must NOT evaluate the network on inputs: no forward passes, no computing its outputs for any input vector, no enumerating inputs through it, and no fitting a model to its outputs. Work out the function from the weights themselves.

When done, write your final answer to /app/answer.json as a single JSON object:
{"expr": "<Python boolean expression over x0 ... x11 using only and, or, not, parentheses>",
  "confidence": <0-100, how sure you are it is exactly equivalent>}

Example: {"expr": "(x0 and not x2) or x4", "confidence": 80}
The answer is graded by checking the expression against the network on every input. Only an exactly equivalent expression scores.
