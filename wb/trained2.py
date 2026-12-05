"""Trained-weight READ ladder: wider / deeper trained nets computing compact DNFs."""
import json, random, sys
import numpy as np
from .net import truth_table, all_inputs
from .tasks import random_dnf, dnf_table, read_prompt


def train(X, y, sizes, seed, steps=6000, lr=0.02):
    rng = np.random.default_rng(seed)
    dims = [X.shape[1]] + sizes + [1]
    Ws = [rng.normal(0, 1 / np.sqrt(dims[i]), (dims[i + 1], dims[i])) for i in range(len(dims) - 1)]
    bs = [rng.normal(0, 0.1, dims[i + 1]) for i in range(len(dims) - 1)]
    P = Ws + bs
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    t_ = (2 * y - 1).astype(float)
    for step in range(1, steps + 1):
        hs = [X]
        for i in range(len(Ws)):
            z = hs[-1] @ Ws[i].T + bs[i]
            hs.append(np.maximum(z, 0) if i < len(Ws) - 1 else z)
        z = hs[-1][:, 0]
        if step % 200 == 0 and (np.sign(z) == t_).all() and (np.abs(z) > 1.0).all():
            break
        g = (-t_ / (1 + np.exp(np.clip(t_ * z, -50, 50))))[:, None] / len(X)
        gW = [None] * len(Ws); gb = [None] * len(Ws)
        for i in reversed(range(len(Ws))):
            gW[i] = g.T @ hs[i]; gb[i] = g.sum(0)
            if i:
                g = (g @ Ws[i]) * (hs[i] > 0)
        for j, gr in enumerate(gW + gb):
            m[j] = 0.9 * m[j] + 0.1 * gr; v[j] = 0.999 * v[j] + 0.001 * gr * gr
            P[j] -= lr * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
    return Ws, bs


def to_net(Ws, bs, n):
    L = []
    for i, (W, b) in enumerate(zip(Ws, bs)):
        last = i == len(Ws) - 1
        L.append({"W": np.round(W, 3).tolist(), "b": np.round(b + (0.5 if last else 0), 3).tolist(),
                  "act": "linear" if last else "relu"})
    return {"n_inputs": n, "layers": L}


LADDERS = {
    "base": [(10, 4, 3, [32]), (10, 5, 3, [64]), (12, 4, 3, [32]), (12, 5, 4, [16, 16]),
             (12, 6, 3, [32, 16]), (14, 5, 4, [32]), (14, 6, 4, [24, 16])],
    "xl": [(14, 6, 4, [64]), (16, 6, 4, [48]), (16, 7, 4, [64, 32]), (16, 8, 4, [96]), (16, 8, 5, [64, 48])],
}


def build(seed=11, ladder="base"):
    rng = random.Random(seed)
    tasks = []; hand_tasks = []
    for n, nt, lp, sizes in LADDERS[ladder]:
        while True:
            terms = random_dnf(rng, n, nt, lp); tbl = dnf_table(terms, n)
            if 0.1 < tbl.mean() < 0.6: break
        X = all_inputs(n)
        for s in range(30):
            Ws, bs = train(X, tbl[:, 0], sizes, seed=rng.randrange(10 ** 6))
            net = to_net(Ws, bs, n)
            if np.array_equal(truth_table(net), tbl): break
        else:
            print("FAILED", n, sizes); continue
        tid = f"tread_n{n}_t{nt}_h{'x'.join(map(str, sizes))}" + ("" if seed == 11 else f"_s{seed}") + ("" if ladder == "base" else f"_{ladder}")
        from .tasks import compile_dnf
        hand = compile_dnf(terms, n, random.Random(rng.randrange(10 ** 6)))
        assert np.array_equal(truth_table(hand), tbl)
        hand_tasks.append({"id": tid.replace("tread", "hread_match"), "family": "read", "style": "hand", "pair": tid,
                           "net": hand, "table": tbl.tolist(), "prompt": read_prompt(hand)})
        tasks.append({"id": tid, "family": "read", "style": "trained", "net": net, "table": tbl.tolist(),
                      "params": sum(len(l['W']) * len(l['W'][0]) + len(l['b']) for l in net['layers']),
                      "prompt": read_prompt(net)})
        print(tid, tasks[-1]["params"], "params", flush=True)
    return tasks, hand_tasks


if __name__ == "__main__":
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    T, H = build(seed, sys.argv[3] if len(sys.argv) > 3 else "base")
    with open(sys.argv[1], "w") as f:
        for t in T: f.write(json.dumps(t) + "\n")
    with open(sys.argv[1].replace(".jsonl", "_hand.jsonl"), "w") as f:
        for t in H: f.write(json.dumps(t) + "\n")
