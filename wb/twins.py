"""Control twins for the 14 matched-pair functions (data/tasks_trained_matched.jsonl).

local : padded LOCALIST ReLU twin. One unit per clause in layer 0, padded to the trained twin's exact
        widths/depth/param count with dense never-firing units (no -50 bias tell), small distractor weights
        filling every zero, per-unit positive rescaling and permutation, 3-decimal rounding.
dist  : DISTRIBUTED hand-built twin. Layer 0 = clause units (+ padding); layer 1 = dense non-negative mixes of
        clause units, each with a random support of >= 2 clauses (no layer-1 unit equals a clause); output = OR.
        Needs 2 hidden layers; for 1-hidden-layer trained twins the widths are chosen to match param count
        (depth differs, recorded in 'depth_match').
Clauses for each function are recovered from the OLD hand-built twin with decode6 and verified exact.
"""
import json
import random
import sys

import numpy as np

from .decoder6 import decode6
from .net import truth_table, all_inputs, forward
from .tasks import read_prompt


def params(sizes):
    return sum(o * i + o for i, o in zip(sizes[:-1], sizes[1:]))


def relu_layers(Ws, bs):
    return [{"W": W.tolist(), "b": b.tolist(), "act": "relu" if i < len(Ws) - 1 else "linear"} for i, (W, b) in enumerate(zip(Ws, bs))]


def clause_row(c, n, rng, dist):
    w = np.array([rng.uniform(-dist, dist) for _ in range(n)])
    for v, pos in c:
        w[v] = 1.0 if pos else -1.0
    return w, -(sum(p for _, p in c) - 1.0)


def pad_rows(m, fan_in, max_in, rng, scale=1.0):
    """Dense rows that never fire: bias below the max reachable pre-activation over inputs in [0, max_in]."""
    W = rng.normal(0, scale, (m, fan_in))
    b = -(np.clip(W, 0, None) * max_in).sum(1) - rng.uniform(0.05, 0.6, m)
    return W, b


def finish(Ws, bs, table, n, rng):
    """Set output bias from the exact gap, rescale/permute hidden units, round, verify."""
    X = all_inputs(n)
    h = X
    for W, b in zip(Ws[:-1], bs[:-1]):
        h = np.maximum(h @ W.T + b, 0)
    s = (h @ Ws[-1].T)[:, 0]
    y = np.asarray(table)[:, 0].astype(bool)
    maxF, minT = s[~y].max(), s[y].min()
    if not minT > maxF + 0.2:
        return None
    bs[-1] = np.array([0.5 - (maxF + minT) / 2])
    # per-unit positive rescale (exact for ReLU) and permutation of every hidden layer
    for li in range(len(Ws) - 1):
        k = Ws[li].shape[0]
        c = np.array([rng.uniform(0.4, 2.5) for _ in range(k)])
        Ws[li] = Ws[li] * c[:, None]; bs[li] = bs[li] * c; Ws[li + 1] = Ws[li + 1] / c[None, :]
        perm = rng.permutation(k)
        Ws[li] = Ws[li][perm]; bs[li] = bs[li][perm]; Ws[li + 1] = Ws[li + 1][:, perm]
    Ws = [np.round(W, 3) for W in Ws]; bs = [np.round(b, 3) for b in bs]
    net = {"n_inputs": n, "layers": relu_layers(Ws, bs)}
    if not np.array_equal(truth_table(net), np.asarray(table)):
        return None
    return net


def build_local(clauses, n, sizes, table, rng):
    k = len(clauses)
    for _ in range(50):
        H = sizes[1:-1]
        rows = [clause_row(c, n, rng, 0.04) for c in clauses]
        W0 = np.array([r[0] for r in rows]); b0 = np.array([r[1] for r in rows])
        pW, pb = pad_rows(H[0] - k, n, 1.0, rng)
        Ws = [np.vstack([W0, pW])]; bs = [np.concatenate([b0, pb])]
        prev = H[0]; max_h = 1.6
        for Hl in H[1:]:  # copy layer: unit i copies clause unit i, small distractors, then padding
            Wc = rng.uniform(-0.04, 0.04, (k, prev)); Wc[np.arange(k), np.arange(k)] = 1.0
            Wp, bp = pad_rows(Hl - k, prev, max_h, rng)
            Ws.append(np.vstack([Wc, Wp])); bs.append(np.concatenate([np.zeros(k), bp])); prev = Hl
        Wo = np.concatenate([rng.uniform(0.8, 1.6, k), rng.normal(0, 1, prev - k)])[None, :]
        Ws.append(Wo); bs.append(np.zeros(1))
        net = finish(Ws, bs, table, n, rng)
        if net is not None:
            return net
    return None


def dist_sizes(n, sizes):
    if len(sizes) == 4:
        return sizes
    target = params(sizes)
    best = None
    for H2 in range(6, 33):
        for H1 in range(8, 129):
            p = params([n, H1, H2, 1])
            if best is None or abs(p - target) < abs(best[0] - target):
                best = (p, [n, H1, H2, 1])
    return best[1]


def build_dist(clauses, n, sizes, table, rng):
    k = len(clauses)
    sz = dist_sizes(n, sizes); H1, H2 = sz[1], sz[2]
    for _ in range(50):
        rows = [clause_row(c, n, rng, 0.04) for c in clauses]
        W0 = np.array([r[0] for r in rows]); b0 = np.array([r[1] for r in rows])
        pW, pb = pad_rows(H1 - k, n, 1.0, rng)
        Ws = [np.vstack([W0, pW])]; bs = [np.concatenate([b0, pb])]
        m = min(H2, max(k, 6))
        M = rng.uniform(-0.04, 0.04, (m, H1))
        cover = np.zeros(k, int)
        for j in range(m):  # support of size >= 2, every clause covered at least twice
            need = [c for c in range(k) if cover[c] < 2]
            S = set(rng.choice(need, min(len(need), 2), replace=False).tolist()) if need else set()
            while len(S) < rng.integers(2, max(3, k // 2 + 1)):
                S.add(int(rng.integers(0, k)))
            for c in S:
                M[j, c] = rng.uniform(0.4, 1.6); cover[c] += 1
        if (cover == 0).any():
            continue
        Wp, bp = pad_rows(H2 - m, H1, 1.6, rng)
        Ws.append(np.vstack([M, Wp])); bs.append(np.concatenate([np.zeros(m), bp]))
        Ws.append(np.concatenate([rng.uniform(0.6, 1.4, m), rng.normal(0, 1, H2 - m)])[None, :]); bs.append(np.zeros(1))
        net = finish(Ws, bs, table, n, rng)
        if net is not None:
            return net, sz
    return None, sz


def build(seed=17):
    rng = np.random.default_rng(seed)
    hand = {}
    for f in ["data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl"]:
        for l in open(f):
            t = json.loads(l); hand[t["pair"]] = t
    out, report = [], []
    for l in open("data/tasks_trained_matched.jsonl"):
        t = json.loads(l)
        n = t["net"]["n_inputs"]; table = t["table"]
        tsizes = [n] + [len(L["W"]) for L in t["net"]["layers"]]
        dec, clauses = decode6(hand[t["id"]]["net"])
        assert np.array_equal(dec, np.array(table)), t["id"]
        tlen = len(t["prompt"])
        for kind in ("local", "dist"):
            for attempt in range(20):
                if kind == "local":
                    net = build_local(clauses, n, tsizes, table, rng); sz = tsizes
                else:
                    net, sz = build_dist(clauses, n, tsizes, table, rng)
                if net is None:
                    continue
                pr = read_prompt(net)
                if abs(len(pr) - tlen) / tlen <= 0.15:
                    break
            assert net is not None, (t["id"], kind)
            p_t, p_w = params(tsizes), params([n] + [len(L["W"]) for L in net["layers"]])
            d6, _ = decode6(net)
            row = {"id": f"twin_{kind}_{t['id']}", "pair": t["id"], "kind": kind,
                   "params": p_w, "params_trained": p_t, "param_ratio": round(p_w / p_t, 3),
                   "depth": len(net["layers"]), "depth_trained": len(t["net"]["layers"]),
                   "prompt_ratio": round(len(pr) / tlen, 3),
                   "decoder6_recovers": bool(np.array_equal(d6, np.array(table)))}
            report.append(row)
            out.append({"id": row["id"], "family": "read", "style": f"twin_{kind}", "pair": t["id"], "net": net,
                        "table": truth_table(net).tolist(), "prompt": pr, "checks": row})
    return out, report


if __name__ == "__main__":
    T, R = build()
    with open(sys.argv[1], "w") as f:
        for t in T:
            f.write(json.dumps(t) + "\n")
    for r in R:
        print(r)
