"""Dose-response: same function, trained with increasing L1 pressure + pruning. Does readability track sparsity?"""
import json, random, sys
import numpy as np
from .net import truth_table, all_inputs
from .tasks import random_dnf, dnf_table, read_prompt, compile_dnf
from .trained2 import to_net


def train_l1(X, y, sizes, seed, lam, steps=8000, lr=0.02):
    rng = np.random.default_rng(seed)
    dims = [X.shape[1]] + sizes + [1]
    Ws = [rng.normal(0, 1 / np.sqrt(dims[i]), (dims[i + 1], dims[i])) for i in range(len(dims) - 1)]
    bs = [rng.normal(0, 0.1, dims[i + 1]) for i in range(len(dims) - 1)]
    P = Ws + bs; m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    t_ = (2 * y - 1).astype(float)
    for step in range(1, steps + 1):
        hs = [X]
        for i in range(len(Ws)):
            z = hs[-1] @ Ws[i].T + bs[i]; hs.append(np.maximum(z, 0) if i < len(Ws) - 1 else z)
        z = hs[-1][:, 0]
        if step > 3000 and step % 200 == 0 and (np.sign(z) == t_).all() and (np.abs(z) > 1.0).all():
            break
        g = (-t_ / (1 + np.exp(np.clip(t_ * z, -50, 50))))[:, None] / len(X)
        gW = [None] * len(Ws); gb = [None] * len(Ws)
        for i in reversed(range(len(Ws))):
            gW[i] = g.T @ hs[i] + lam * np.sign(Ws[i]); gb[i] = g.sum(0)
            if i: g = (g @ Ws[i]) * (hs[i] > 0)
        for j, gr in enumerate(gW + gb):
            m[j] = 0.9 * m[j] + 0.1 * gr; v[j] = 0.999 * v[j] + 0.001 * gr * gr
            P[j] -= lr * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
    return Ws, bs


def prune(net, tbl):
    """Greedily zero smallest weights while the truth table stays exact. Also drop all-zero hidden units' effect."""
    W = [np.array(L["W"], float) for L in net["layers"]]
    flat = sorted(((abs(W[l][i, j]), l, i, j) for l in range(len(W)) for i in range(W[l].shape[0]) for j in range(W[l].shape[1])))
    for a, l, i, j in flat:
        if a == 0: continue
        old = W[l][i, j]; W[l][i, j] = 0
        for k, L in enumerate(net["layers"]): L["W"] = W[k].tolist()
        if not np.array_equal(truth_table(net), tbl):
            W[l][i, j] = old
    for k, L in enumerate(net["layers"]): L["W"] = W[k].tolist()
    return net


def nnz(net):
    w = np.concatenate([np.ravel(L["W"]) for L in net["layers"]]); return float((w != 0).mean())


def build(seed=41):
    rng = random.Random(seed); tasks = []
    for k, (n, nt, lp, sizes) in enumerate([(12, 5, 3, [32]), (12, 6, 3, [32]), (12, 5, 4, [32]), (14, 5, 3, [32])]):
        while True:
            terms = random_dnf(rng, n, nt, lp); tbl = dnf_table(terms, n)
            if 0.1 < tbl.mean() < 0.6: break
        X = all_inputs(n)
        for cond, lam, do_prune in [("dense", 0.0, False), ("l1", 3e-3, False), ("l1_pruned", 3e-3, True)]:
            for s in range(20):
                Ws, bs = train_l1(X, tbl[:, 0], sizes, rng.randrange(10 ** 6), lam)
                net = to_net(Ws, bs, n)
                if np.array_equal(truth_table(net), tbl): break
            else:
                print("FAIL", k, cond); continue
            if do_prune: net = prune(net, tbl)
            tid = f"sparse_f{k}_{cond}"
            tasks.append({"id": tid, "family": "read", "style": cond, "func": k, "nnz": nnz(net), "net": net,
                          "table": tbl.tolist(), "prompt": read_prompt(net)})
            print(tid, f"nnz={nnz(net):.2f}", flush=True)
    return tasks


if __name__ == "__main__":
    T = build()
    with open(sys.argv[1], "w") as f:
        for t in T: f.write(json.dumps(t) + "\n")
