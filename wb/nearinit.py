"""NearInit tier: edit GIVEN weights to compute a target function within an MSE budget of those weights.

Anti-recall: a textbook construction is far from a random init, so it blows the budget. The model has to
work out what the given random weights already compute and make a small, targeted change.

Variants
  full     : every parameter may change; budget = k * (our min-distance reference)
  readout  : layer 0 frozen (random ReLU features); only the output layer may change
  surgical : start from a TRAINED net for f; make it compute f' (f with a few inputs flipped) with a minimal edit
Feasibility is proven per task by a penalty-method solver that finds a solution and its distance d_ref.
"""
import json
import random
import sys

import numpy as np

from .net import truth_table, all_inputs, forward
from .tasks import random_dnf, dnf_table, FORMAT


def flat(net):
    return np.concatenate([np.ravel(L[k]) for L in net["layers"] for k in ("W", "b")]).astype(float)


def mse(a, b):
    return float(np.mean((flat(a) - flat(b)) ** 2))


def init_net(n, h, rng):
    W1 = np.round(rng.normal(0, np.sqrt(2 / n), (h, n)), 3); b1 = np.round(rng.normal(0, 0.3, h), 3)
    W2 = np.round(rng.normal(0, np.sqrt(1 / h), (1, h)), 3); b2 = np.round(rng.normal(0, 0.1, 1), 3)
    return {"n_inputs": n, "layers": [{"W": W1.tolist(), "b": b1.tolist(), "act": "relu"},
                                      {"W": W2.tolist(), "b": b2.tolist(), "act": "linear"}]}


def min_edit(net0, table, trainable=("W1", "b1", "W2", "b2"), margin=0.05, steps=30000, lr=0.003):
    """Penalty method: minimize mean((theta-theta0)^2) subject to every output on the right side of 0.5 by margin."""
    X = all_inputs(net0["n_inputs"]); t = 2 * np.asarray(table)[:, 0] - 1.0
    P0 = {"W1": np.array(net0["layers"][0]["W"]), "b1": np.array(net0["layers"][0]["b"]),
          "W2": np.array(net0["layers"][1]["W"]), "b2": np.array(net0["layers"][1]["b"])}
    P = {k: v.copy() for k, v in P0.items()}
    N = sum(v.size for v in P0.values())
    m = {k: np.zeros_like(v) for k, v in P.items()}; s = {k: np.zeros_like(v) for k, v in P.items()}
    C = 1.0
    best = None
    for step in range(1, steps + 1):
        Z1 = X @ P["W1"].T + P["b1"]; H = np.maximum(Z1, 0)
        u = (H @ P["W2"].T + P["b2"])[:, 0] - 0.5
        viol = np.maximum(margin - t * u, 0)
        if step % 500 == 0:
            if (viol == 0).all():
                cand = {k: np.round(v, 4) for k, v in P.items()}
                d = sum(float(np.sum((cand[k] - P0[k]) ** 2)) for k in P) / N
                if best is None or d < best[0]:
                    best = (d, cand)
            else:
                C *= 1.5
        gu = -C * t * (viol > 0) / len(X)
        g = {"W2": gu[None, :] @ H, "b2": np.array([gu.sum()])}
        gH = gu[:, None] @ P["W2"] * (Z1 > 0)
        g["W1"] = gH.T @ X; g["b1"] = gH.sum(0)
        for k in P:
            if k not in trainable:
                continue
            gr = g[k] + 2 * (P[k] - P0[k]) / N
            m[k] = 0.9 * m[k] + 0.1 * gr; s[k] = 0.999 * s[k] + 0.001 * gr * gr
            P[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)
    if best is None:
        return None, None
    d, c = best
    net = {"n_inputs": net0["n_inputs"], "layers": [
        {"W": c["W1"].tolist(), "b": c["b1"].tolist(), "act": "relu"},
        {"W": c["W2"].tolist(), "b": c["b2"].tolist(), "act": "linear"}]}
    if not np.array_equal(truth_table(net), np.asarray(table)):
        return None, None
    return net, mse(net, net0)


def expr_of(terms):
    return " or ".join("(" + " and ".join(f"x{v}" if p else f"not x{v}" for v, p in t) + ")" for t in terms)


def prompt(net0, target_txt, budget, frozen):
    fz = ("Layer 0 (W and b) is FROZEN: return it exactly unchanged. Only layer 1 may change.\n" if frozen else "")
    return f"""You are given the weights of a small neural network. Edit them so the network computes a target boolean function, while staying CLOSE to the given weights. Do not train anything; reason it out.

{FORMAT}

Given network (theta_0):
```json
{json.dumps(net0)}
```

Target: output 1 exactly when {target_txt}, and 0 otherwise. It must be correct on all {2 ** net0['n_inputs']} inputs.
Keep the same architecture (same layer shapes and activations).
{fz}Distance budget: MSE = mean over EVERY entry of every W and b of (new - given)^2 must be <= {budget:.5f}.
(A solution within this budget is known to exist. Building a network from scratch will be far outside it.)

End your reply with a JSON code block:
```json
{{"net": <network JSON>, "confidence": <0-100, how sure you are it is exactly correct AND within budget>}}
```"""


def build(seed=5):
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    tasks = []
    n, h = 6, 10
    made = {"full": 0, "readout": 0, "surgical": 0}
    attempts = 0
    while min(made.values()) < 4 and attempts < 200:
        attempts += 1
        terms = random_dnf(rng, n, 2, 2)
        tbl = dnf_table(terms, n)
        if not 0.15 < tbl.mean() < 0.6:
            continue
        net0 = init_net(n, h, nrng)
        if made["full"] < 4:
            sol, d = min_edit(net0, tbl)
            if sol is not None and d > 1e-4:
                for mult, tag in ((3.0, "loose"), (1.5, "tight")):
                    tasks.append({"id": f"near_full_{tag}_{made['full']}", "family": "nearinit", "variant": "full",
                                  "net0": net0, "table": tbl.tolist(), "budget": d * mult, "d_ref": d, "frozen": [],
                                  "prompt": prompt(net0, expr_of(terms), d * mult, False)})
                made["full"] += 1
        if made["readout"] < 4:
            sol, d = min_edit(net0, tbl, trainable=("W2", "b2"))
            if sol is not None:
                tasks.append({"id": f"near_readout_{made['readout']}", "family": "nearinit", "variant": "readout",
                              "net0": net0, "table": tbl.tolist(), "budget": d * 2, "d_ref": d, "frozen": [0],
                              "prompt": prompt(net0, expr_of(terms), d * 2, True)})
                made["readout"] += 1
        if made["surgical"] < 4:
            base, _ = min_edit(net0, tbl)  # a trained-like net for f, near a random init
            if base is None:
                continue
            flips = rng.sample(range(2 ** n), 2)
            tbl2 = tbl.copy(); tbl2[flips, 0] = 1 - tbl2[flips, 0]
            sol, d = min_edit(base, tbl2)
            if sol is not None and d > 1e-5:
                X = all_inputs(n).astype(int)
                fl = [ "".join(map(str, X[i])) for i in flips]
                desc = (f"the network's CURRENT function is kept on every input EXCEPT these two inputs (written x0x1x2x3x4x5), "
                        f"whose outputs must be flipped: {fl[0]}, {fl[1]}. For reference, the current function is: {expr_of(terms)}")
                tasks.append({"id": f"near_surgical_{made['surgical']}", "family": "nearinit", "variant": "surgical",
                              "net0": base, "table": tbl2.tolist(), "budget": d * 2, "d_ref": d, "frozen": [],
                              "prompt": prompt(base, desc, d * 2, False)})
                made["surgical"] += 1
        print(made, flush=True)
    return tasks


def grade_nearinit(task, ans):
    r = {}
    net = ans["net"]
    net0 = task["net0"]
    for L, L0 in zip(net["layers"], net0["layers"]):
        if np.shape(L["W"]) != np.shape(L0["W"]) or np.shape(L["b"]) != np.shape(L0["b"]) or L.get("act") != L0["act"]:
            r["violations"] = ["architecture changed"]
            r["pass"] = False
            return r
    for li in task["frozen"]:
        if not (np.allclose(net["layers"][li]["W"], net0["layers"][li]["W"], atol=1e-9)
                and np.allclose(net["layers"][li]["b"], net0["layers"][li]["b"], atol=1e-9)):
            r.setdefault("violations", []).append(f"frozen layer {li} changed")
    d = mse(net, net0)
    tt = truth_table(net); tgt = np.asarray(task["table"])
    r["acc"] = float((tt == tgt).mean())
    r["dist_ratio"] = d / task["d_ref"]
    r["within_budget"] = d <= task["budget"] + 1e-12
    r["pass"] = bool(np.array_equal(tt, tgt)) and r["within_budget"] and not r.get("violations")
    return r


if __name__ == "__main__":
    T = build()
    with open(sys.argv[1], "w") as f:
        for t in T:
            f.write(json.dumps(t) + "\n")
    print(len(T), "tasks")
