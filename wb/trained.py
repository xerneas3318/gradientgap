"""Paired READ tasks: the SAME boolean function as (a) a hand-built obfuscated net and (b) a gradient-trained net.

Hypothesis: models decode clean constructions (pattern recall) but not distributed trained weights.
"""
import json
import random
import sys
import numpy as np

from .net import truth_table, all_inputs
from .tasks import random_dnf, dnf_table, compile_dnf, read_prompt


def train_mlp(X, y, hidden, seed, steps=20000, lr=0.03):
    rng = np.random.default_rng(seed)
    n = X.shape[1]
    W1 = rng.normal(0, 1 / np.sqrt(n), (hidden, n)); b1 = rng.normal(0, 0.1, hidden)
    W2 = rng.normal(0, 1 / np.sqrt(hidden), (1, hidden)); b2 = np.zeros(1)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    t_ = (2 * y - 1).astype(float)  # +-1 targets, hinge-ish logistic loss with margin
    for step in range(1, steps + 1):
        H = np.maximum(X @ W1.T + b1, 0)
        z = (H @ W2.T + b2)[:, 0]
        # logistic loss on margin
        s = -t_ / (1 + np.exp(t_ * z))
        gz = s[:, None] / len(X)
        gW2 = gz.T @ H; gb2 = gz.sum(0)
        gH = gz @ W2 * (H > 0)
        gW1 = gH.T @ X; gb1 = gH.sum(0)
        for i, g in enumerate([gW1, gb1, gW2, gb2]):
            m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        if step % 500 == 0 and (np.sign(z) == t_).all() and (np.abs(z) > 1.0).all():
            break
    return params


def trained_net(table, n, hidden, seed):
    X = all_inputs(n); y = np.asarray(table)[:, 0]
    for s in range(seed, seed + 20):
        W1, b1, W2, b2 = train_mlp(X, y, hidden, s)
        net = {"n_inputs": n, "layers": [
            {"W": np.round(W1, 3).tolist(), "b": np.round(b1, 3).tolist(), "act": "relu"},
            {"W": np.round(W2, 3).tolist(), "b": np.round(b2 + 0.5, 3).tolist(), "act": "linear"}]}
        if np.array_equal(truth_table(net), np.asarray(table)):
            return net
    raise RuntimeError("training failed")


def build(seed=7):
    rng = random.Random(seed)
    tasks = []
    for n, nt, lp, hidden in [(6, 2, 2, 8), (6, 3, 2, 8), (8, 2, 3, 10), (8, 3, 3, 12), (10, 3, 3, 12), (10, 4, 3, 16)]:
        while True:
            terms = random_dnf(rng, n, nt, lp)
            tbl = dnf_table(terms, n)
            if 0.1 < tbl.mean() < 0.6:
                break
        base = f"pair_n{n}_t{nt}_{len(tasks) // 2}"
        hand = compile_dnf(terms, n, rng)
        assert np.array_equal(truth_table(hand), tbl)
        tr = trained_net(tbl, n, hidden, seed=rng.randrange(10 ** 6))
        for style, net in (("hand", hand), ("trained", tr)):
            tasks.append({"id": f"{base}_{style}", "family": "read", "style": style, "pair": base, "net": net,
                          "table": truth_table(net).tolist(), "prompt": read_prompt(net)})
    return tasks


if __name__ == "__main__":
    tasks = build()
    with open(sys.argv[1] if len(sys.argv) > 1 else "data/tasks_trained.jsonl", "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(len(tasks), [t["id"] for t in tasks])
