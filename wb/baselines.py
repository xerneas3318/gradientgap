"""No-model analyses for issues #9 and #14 on the 14 trained matched nets.

#14  Weight-free baselines: constant answer, best 2-input rule, least-squares linear threshold, and a
     random-DNF "shape guess" with the same clause count as the target (1,000 draws per task).
#9   Error analysis of every failed trained-net answer: are wrong rows borderline (small output margin)?
     Does the answer miss part of the rule (subset), add to it (superset), or both?

usage: python3 -m wb.baselines   (writes analysis/baselines.json and prints a summary)
"""
import itertools
import json
import os
import random
from collections import defaultdict

import numpy as np

from .grade import extract_json, eval_expr
from .net import all_inputs, forward

MODELS = ["haiku", "sonnet", "opus", "claude-fable-5-2"]
RUNS = ["runs_ladder", "runs_ladder_sample2"]


def load_tasks():
    return [json.loads(l) for l in open("data/tasks_trained_matched.jsonl")]


def n_clauses(task):
    """Clause count of the target, read from the matched hand-built twin (one step unit per clause)."""
    hid = task["id"].replace("tread_", "hread_match_")
    for f in ("data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl"):
        for l in open(f):
            t = json.loads(l)
            if t["id"] == hid:
                return sum(1 for b in t["net"]["layers"][0]["b"] if b > -20)
    return None


def random_dnf_acc(y, X, k, rng, draws=1000):
    n = X.shape[1]
    accs = []
    for _ in range(draws):
        out = np.zeros(len(y), bool)
        for _ in range(k):
            vs = rng.sample(range(n), rng.choice([2, 3, 4]))
            term = np.ones(len(y), bool)
            for v in vs:
                term &= (X[:, v] == 1) if rng.random() < 0.65 else (X[:, v] == 0)
            out |= term
        accs.append(float((out == y).mean()))
    return accs


def baselines(tasks):
    rng = random.Random(0)
    res = {}
    for t in tasks:
        n = t["net"]["n_inputs"]
        X = all_inputs(n).astype(int)
        y = np.array(t["table"])[:, 0].astype(bool)
        N = len(y)
        const = max(y.mean(), 1 - y.mean())
        best2 = 0.0
        for i, j in itertools.combinations(range(n), 2):
            a = 0
            for u in (0, 1):
                for v in (0, 1):
                    m = (X[:, i] == u) & (X[:, j] == v)
                    a += max(y[m].sum(), m.sum() - y[m].sum())
            best2 = max(best2, a / N)
        A = np.c_[X, np.ones(N)].astype(float)
        with np.errstate(all="ignore"):
            w = np.linalg.lstsq(A, 2 * y.astype(float) - 1, rcond=None)[0]
            lin = float(((A @ w > 0) == y).mean())
        k = n_clauses(t) or 5
        rd = random_dnf_acc(y, X, k, rng)
        res[t["id"]] = {"constant": float(const), "best_2_input": float(best2), "linear": lin,
                        "clauses": k, "random_dnf": rd}
    return res


def errors(tasks, base):
    by_id = {t["id"]: t for t in tasks}
    out = defaultdict(list)
    for run in RUNS:
        for l in open(os.path.join(run, "results.jsonl")):
            r = json.loads(l)
            t = by_id.get(r["id"])
            if t is None or r["model"] not in MODELS:
                continue
            text = open(os.path.join(run, r["model"], r["id"] + ".txt")).read()
            ans = extract_json(text) or {}
            n = t["net"]["n_inputs"]
            y = np.array(t["table"])[:, 0].astype(bool)
            rd = base[t["id"]]["random_dnf"]
            row = {"id": t["id"], "run": run, "pass": r["pass"], "acc": r.get("acc"), "confidence": r.get("confidence")}
            try:
                got = eval_expr(ans["expr"], n)[:, 0].astype(bool)
            except Exception:
                row["kind"] = "no valid answer"
                out[r["model"]].append(row)
                continue
            acc = float((got == y).mean())
            row["random_dnf_percentile"] = float(np.mean([a < acc for a in rd]) * 100)
            if r["pass"]:
                row["kind"] = "exact"
            else:
                miss = (y & ~got).sum()   # rule true, answer false
                extra = (~y & got).sum()  # rule false, answer true
                row["kind"] = ("constant" if got.all() or (~got).all()
                               else "subset (misses part of the rule)" if extra == 0
                               else "superset (adds to the rule)" if miss == 0 else "both")
                z = forward(t["net"], all_inputs(n))[:, 0] - 0.5
                wrong = got != y
                margin = np.abs(z)
                row["wrong_rows"] = int(wrong.sum())
                row["margin_wrong_vs_right"] = [float(np.median(margin[wrong])), float(np.median(margin[~wrong]))]
            out[r["model"]].append(row)
    return out


def main():
    tasks = load_tasks()
    base = baselines(tasks)
    err = errors(tasks, base)
    summary = {"baselines_mean": {k: float(np.mean([b[k] for b in base.values()]))
                                  for k in ("constant", "best_2_input", "linear")},
               "random_dnf_mean": float(np.mean([np.mean(b["random_dnf"]) for b in base.values()])),
               "random_dnf_p95": float(np.mean([np.percentile(b["random_dnf"], 95) for b in base.values()]))}
    per_model = {}
    for m in MODELS:
        rows = err[m]
        fails = [r for r in rows if not r["pass"]]
        kinds = defaultdict(int)
        for r in fails:
            kinds[r["kind"]] += 1
        pct = [r["random_dnf_percentile"] for r in rows if "random_dnf_percentile" in r]
        mw = [r["margin_wrong_vs_right"] for r in fails if "margin_wrong_vs_right" in r]
        per_model[m] = {"attempts": len(rows), "fails": len(fails), "fail_kinds": dict(kinds),
                        "median_percentile_vs_random_dnf": float(np.median(pct)) if pct else None,
                        "share_beating_random_dnf_p95": float(np.mean([p >= 95 for p in pct])) if pct else None,
                        "median_margin_on_wrong_rows": float(np.median([a for a, _ in mw])) if mw else None,
                        "median_margin_on_right_rows": float(np.median([b for _, b in mw])) if mw else None}
    os.makedirs("analysis", exist_ok=True)
    json.dump({"summary": summary, "per_model": per_model,
               "per_task_baselines": {k: {kk: vv for kk, vv in v.items() if kk != "random_dnf"} for k, v in base.items()},
               "per_answer": err}, open("analysis/baselines.json", "w"), indent=1)
    print(json.dumps({"summary": summary, "per_model": per_model}, indent=1))


if __name__ == "__main__":
    main()
