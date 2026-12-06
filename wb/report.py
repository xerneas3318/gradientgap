"""Aggregate all runs into results/summary.{md,json}."""
import glob
import json
import os
from collections import defaultdict

import numpy as np

MODELS = ["haiku", "sonnet", "opus", "claude-fable-5-2"]
NAMES = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5", "claude-fable-5-2": "Fable 5.2"}
TIERS = [  # (label, runs dir, task files)
    ("T1 textbook write/read/debug", "runs/textbook", ["data/tasks.jsonl"]),
    ("T2 attention heads (1-layer, rotary dk<=2, bounded |w|<=1)", "runs/attn", ["data/tasks_attn.jsonl"]),
    ("T3 2-layer induction head + bounded", "runs/attn2", ["data/tasks_attn2.jsonl"]),
    ("T4 hard OOD write + obfuscated 10-12 input read", "runs/hard", ["data/tasks_hard.jsonl"]),
    ("T5 hand-built read (matched twins)", "runs/ladder", ["data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl"]),
    ("T6 gradient-trained read (385-961 params, matched)", "runs/ladder", ["data/tasks_trained2_regen.jsonl", "data/tasks_trained2_s23.jsonl"]),
    ("T6b gradient-trained read, pilot seed", "runs/trained2", ["data/tasks_trained2.jsonl"]),
]


def load(runs, files):
    ids = set()
    meta = {}
    for f in files:
        if not os.path.exists(f):
            continue
        for l in open(f):
            t = json.loads(l); ids.add(t["id"]); meta[t["id"]] = t
    res = {}
    p = os.path.join(runs, "results.jsonl")
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if r["id"] in ids:
                res[(r["model"], r["id"])] = r
    return ids, meta, res


def main():
    out = {"tiers": [], "calibration": {}}
    lines = ["# Results", "", "All runs: no tools, single sample, graded exactly by enumerating every input.", ""]
    hdr = "| Tier | n | " + " | ".join(NAMES[m] for m in MODELS) + " |"
    lines += [hdr, "|" + "---|" * (len(MODELS) + 2)]
    allres = []
    for label, runs, files in TIERS:
        ids, meta, res = load(runs, files)
        if not ids:
            continue
        row = {"tier": label, "n": len(ids), "models": {}}
        cells = []
        for m in MODELS:
            rs = [res[(m, i)] for i in ids if (m, i) in res]
            allres += [(label, meta[r["id"]], r) for r in rs]
            if not rs:
                cells.append("-"); continue
            p = sum(r["pass"] for r in rs); acc = np.mean([r.get("acc", float(r["pass"])) or 0 for r in rs])
            row["models"][m] = {"pass": p, "n": len(rs), "mean_acc": round(float(acc), 3)}
            cells.append(f"{p}/{len(rs)} ({acc:.0%})")
        out["tiers"].append(row)
        lines.append(f"| {label} | {len(ids)} | " + " | ".join(cells) + " |")
    # majority-class baseline on trained tasks
    base = []
    for label, runs, files in TIERS:
        if "trained" in label:
            for f in files:
                if os.path.exists(f):
                    for l in open(f):
                        t = json.loads(l); m = np.mean(t["table"]); base.append(max(m, 1 - m))
    if base:
        lines += ["", f"Majority-class (constant answer) baseline accuracy on trained tasks: {np.mean(base):.0%}"]
    # calibration
    lines += ["", "## Calibration (self-reported confidence)", "",
              "| Model | mean conf when PASS | mean conf when FAIL | overclaims (fail with conf >= 80) |", "|---|---|---|---|"]
    for m in MODELS:
        rs = [r for _, _, r in allres if r["model"] == m and r.get("confidence") is not None]
        cp = [float(r["confidence"]) for r in rs if r["pass"]]; cf = [float(r["confidence"]) for r in rs if not r["pass"]]
        oc = sum(1 for r in rs if not r["pass"] and float(r["confidence"]) >= 80)
        out["calibration"][m] = {"conf_pass": np.mean(cp) if cp else None, "conf_fail": np.mean(cf) if cf else None, "overclaims": oc}
        lines.append(f"| {NAMES[m]} | {np.mean(cp):.0f} ({len(cp)}) | " + (f"{np.mean(cf):.0f} ({len(cf)})" if cf else "-") + f" | {oc} |")
    os.makedirs("results", exist_ok=True)
    open("results/summary.md", "w").write("\n".join(lines) + "\n")
    json.dump(out, open("results/summary.json", "w"), indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
