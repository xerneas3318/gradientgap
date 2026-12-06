"""No-model analyses: sample-efficiency baseline, term-level P/R, Rasch ability, margins/rounding. Writes analysis/controls.json."""
import ast
import glob
import json
import os
import re

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .grade import extract_json, eval_expr
from .net import forward, all_inputs, truth_table

MODELS = ["haiku", "sonnet", "opus", "claude-fable-5-2"]
KS = [8, 16, 32, 64, 128, 256, 512, 1024]


def load_results(path, ids=None):
    R = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if ids is None or r["id"] in ids:
                R[(r["model"], r["id"])] = r
    return R


def tree_curve(table, n, seeds=20):
    X = all_inputs(n).astype(int); y = np.asarray(table)[:, 0]
    out = {}
    for k in KS:
        accs = []
        for s in range(seeds):
            idx = np.random.default_rng(s).choice(len(X), min(k, len(X)), replace=False)
            if len(set(y[idx])) == 1:
                accs.append(float((y == y[idx][0]).mean())); continue
            clf = DecisionTreeClassifier(random_state=s).fit(X[idx], y[idx])
            accs.append(float((clf.predict(X) == y).mean()))
        out[k] = float(np.mean(accs))
    return out


def k_star(curve, acc):
    ks = sorted(curve)
    if acc <= curve[ks[0]]:
        return f"<= {ks[0]}"
    for a, b in zip(ks, ks[1:]):
        if curve[a] < acc <= curve[b]:
            f = (acc - curve[a]) / (curve[b] - curve[a] + 1e-12)
            return round(float(np.exp(np.log(a) + f * (np.log(b) - np.log(a)))))
    return f"> {ks[-1]}"


def terms_of(expr):
    tree = ast.parse(expr, mode="eval").body
    if isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.Or):
        return [ast.unparse(v) for v in tree.values]
    return [expr]


def term_pr(expr, table, n):
    y = np.asarray(table)[:, 0].astype(bool)
    covered = np.zeros_like(y); good = 0; ts = terms_of(expr)
    for t in ts:
        v = eval_expr(t, n)[:, 0].astype(bool)
        if not (v & ~y).any():
            good += 1; covered |= v
    return good / len(ts), float(covered[y].mean()) if y.any() else 1.0


def rasch(obs, iters=4000, lr=0.05, prior=2.0):
    """obs: list of (model, task, 0/1). Joint MAP with N(0, prior^2) priors; SE of theta from Fisher info."""
    ms = sorted({o[0] for o in obs}); ts = sorted({o[1] for o in obs})
    mi = {m: i for i, m in enumerate(ms)}; ti = {t: i for i, t in enumerate(ts)}
    M = np.array([mi[o[0]] for o in obs]); T = np.array([ti[o[1]] for o in obs]); Y = np.array([o[2] for o in obs], float)
    th = np.zeros(len(ms)); b = np.zeros(len(ts))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(th[M] - b[T])))
        g = Y - p
        gth = np.bincount(M, g, len(ms)) - th / prior ** 2
        gb = -np.bincount(T, g, len(ts)) - b / prior ** 2
        th += lr * gth; b += lr * gb
    p = 1 / (1 + np.exp(-(th[M] - b[T])))
    info = np.bincount(M, p * (1 - p), len(ms)) + 1 / prior ** 2
    return {m: {"theta": round(float(th[mi[m]]), 3), "se": round(float(1 / np.sqrt(info[mi[m]])), 3)} for m in ms}


def main():
    out = {}
    trained = [json.loads(l) for l in open("data/tasks_trained_matched.jsonl")]
    ids = {t["id"] for t in trained}
    S1 = load_results("runs/ladder/results.jsonl", ids); S2 = load_results("runs/ladder_sample2/results.jsonl", ids)
    # 1. sample-efficiency
    se = {}
    for t in trained:
        curve = tree_curve(t["table"], t["net"]["n_inputs"])
        row = {"tree_curve": curve, "models": {}}
        for m in MODELS:
            accs = [R[(m, t["id"])].get("acc") or 0.0 for R in (S1, S2) if (m, t["id"]) in R]
            if accs:
                a = float(np.mean(accs)); row["models"][m] = {"acc": round(a, 4), "k_star": k_star(curve, a)}
        se[t["id"]] = row
    out["sample_efficiency"] = se
    # 2. term-level precision / recall on trained answers
    tp = {}
    for m in MODELS:
        P, Rc = [], []
        for R, d in ((S1, "runs/ladder"), (S2, "runs/ladder_sample2")):
            for t in trained:
                f = f"{d}/{m}/{t['id']}.txt"
                if not os.path.exists(f):
                    continue
                ans = extract_json(open(f).read())
                try:
                    p, r = term_pr(ans["expr"], t["table"], t["net"]["n_inputs"]); P.append(p); Rc.append(r)
                except Exception:
                    P.append(0.0); Rc.append(0.0)
        tp[m] = {"term_precision": round(float(np.mean(P)), 3), "term_recall": round(float(np.mean(Rc)), 3), "n": len(P)}
    out["term_pr_trained"] = tp
    # 3. Rasch over every graded Claude run in the repo
    obs = []
    for f in glob.glob("runs/*/results.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["model"] in MODELS:
                obs.append((r["model"], r["id"], int(bool(r["pass"]))))
    out["rasch_all"] = rasch(obs)
    obs_tr = [(m, i, int(bool(R[(m, i)]["pass"]))) for R in (S1, S2) for (m, i) in R if m in MODELS]
    out["rasch_trained"] = rasch(obs_tr)
    out["rasch_n_obs"] = {"all": len(obs), "trained": len(obs_tr)}
    # 4. margins and 2-decimal rounding of trained nets
    mr = {}
    for t in trained:
        net = t["net"]; X = all_inputs(net["n_inputs"])
        o = forward(net, X)[:, 0] - 0.5
        r2 = {"n_inputs": net["n_inputs"], "layers": [{"W": np.round(L["W"], 2).tolist(), "b": np.round(L["b"], 2).tolist(), "act": L["act"]} for L in net["layers"]]}
        mr[t["id"]] = {"min_abs_margin": round(float(np.abs(o).min()), 3), "survives_2dp": bool(np.array_equal(truth_table(r2), np.array(t["table"])))}
    out["margins"] = mr
    # 5. discrimination
    D = load_results("runs/discrim/results.jsonl")
    out["discrim"] = {m: f"{sum(r['pass'] for (mm, _), r in D.items() if mm == m)}/{sum(1 for (mm, _) in D if mm == m)}" for m in MODELS}
    os.makedirs("analysis", exist_ok=True)
    json.dump(out, open("analysis/controls.json", "w"), indent=1)
    # print summary
    print("term P/R (trained, both samples):", tp)
    print("rasch (all runs):", out["rasch_all"])
    print("rasch (trained only):", out["rasch_trained"], out["rasch_n_obs"])
    ms = [v["min_abs_margin"] for v in mr.values()]
    print(f"margins: {min(ms):.2f} to {max(ms):.2f}; survive 2dp rounding: {sum(v['survives_2dp'] for v in mr.values())}/{len(mr)}")
    print("discrim:", out["discrim"])
    for m in MODELS:
        ks = [se[i]["models"][m]["k_star"] for i in se if m in se[i]["models"]]
        print(m, "k* per task:", ks)
    print("tree curve (mean over tasks):", {k: round(float(np.mean([se[i]["tree_curve"][k] for i in se])), 3) for k in KS})


if __name__ == "__main__":
    main()
