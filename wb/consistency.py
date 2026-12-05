"""Issue #20: test-retest consistency on identical matched trained tasks.

Samples per (model, task): runs_ladder (sample 1), runs_ladder_sample2 (sample 2),
runs_repeat/rep1..repK. All use data/tasks_trained_matched.jsonl (the trained twins in
data/tasks_ladder.jsonl are byte-identical nets; checked below).

usage: python3 -m wb.consistency [--repeat runs_repeat]
writes results/repeat_noise.{md,json}
"""
import argparse
import itertools
import json
import os
from collections import defaultdict

import numpy as np

MODELS = ["haiku", "sonnet", "opus", "claude-fable-5-2"]
NAMES = {"haiku": "Haiku", "sonnet": "Sonnet", "opus": "Opus", "claude-fable-5-2": "Fable"}
TASKS = "data/tasks_trained_matched.jsonl"


def check_identical():
    a = {t["id"]: t["net"] for t in map(json.loads, open(TASKS))}
    b = {t["id"]: t["net"] for t in map(json.loads, open("data/tasks_ladder.jsonl"))}
    bad = [i for i in a if b.get(i) != a[i]]
    assert not bad, f"ladder nets differ from matched file: {bad}"
    return set(a)


def load(repeat):
    ids = check_identical()
    S = defaultdict(dict)  # (model, task) -> {sample_name: result}
    for name, path in [("s1", "runs_ladder/results.jsonl"), ("s2", "runs_ladder_sample2/results.jsonl")]:
        for r in map(json.loads, open(path)):
            if r["id"] in ids:
                S[(r["model"], r["id"])][name] = r
    p = os.path.join(repeat, "results.jsonl")
    if os.path.exists(p):
        meta = json.load(open(os.path.join(repeat, "meta.json")))
        assert meta["tasks_file"] == TASKS, "repeat runs must use the matched task file"
        for r in map(json.loads, open(p)):
            if r.get("error"):  # CLI/billing failure, not a real answer (e.g. missing usage credits)
                continue
            S[(r["model"], r["id"])][f"r{r['rep']}"] = r
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", default="runs_repeat")
    a = ap.parse_args()
    S = load(a.repeat)
    # tasks with more than the two original samples for every model
    rep_ids = sorted({i for (m, i), d in S.items() if len(d) > 2})
    out = {"tasks": rep_ids, "models": {}}
    lines = ["# Repeat-run noise (issue #20)", "",
             f"Identical task file `{TASKS}`; {len(rep_ids)} trained matched tasks; "
             "samples = 2 earlier runs (`runs_ladder`, `runs_ladder_sample2`) + repeats in `runs_repeat`.", "",
             "Per-task pass pattern (1 = pass), one character per sample in order s1 s2 r1 r2 r3:", "",
             "| Task | " + " | ".join(NAMES[m] for m in MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for i in rep_ids:
        cells = []
        for m in MODELS:
            d = S[(m, i)]
            cells.append("`" + "".join(str(int(d[k]["pass"])) for k in sorted(d, key=lambda k: (k[0] != "s", k))) + "`")
        lines.append(f"| {i} | " + " | ".join(cells) + " |")

    lines += ["", "Consistency per model:", "",
              "| Model | Samples/task | Pass rate | Pairwise agreement | Tasks all-same | Flip tasks | Mean acc SD |",
              "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        agree, allsame, flips, sds, passes, k = [], 0, [], [], [], []
        for i in rep_ids:
            d = S[(m, i)]
            ps = [int(r["pass"]) for r in d.values()]
            accs = [r.get("acc") or 0.0 for r in d.values()]
            k.append(len(ps)); passes += ps
            pairs = list(itertools.combinations(ps, 2))
            agree.append(np.mean([x == y for x, y in pairs]))
            if len(set(ps)) == 1:
                allsame += 1
            else:
                flips.append(i)
            sds.append(np.std(accs, ddof=1))
        row = {"samples_per_task": sorted(set(k)), "pass_rate": float(np.mean(passes)),
               "pairwise_agreement": float(np.mean(agree)), "tasks_all_same": allsame,
               "flip_tasks": flips, "mean_acc_sd": float(np.mean(sds))}
        out["models"][m] = row
        lines.append(f"| {NAMES[m]} | {'/'.join(map(str, row['samples_per_task']))} | {row['pass_rate']:.0%} | "
                     f"{row['pairwise_agreement']:.0%} | {allsame}/{len(rep_ids)} | {len(flips)} | {row['mean_acc_sd']:.3f} |")
    lines += ["", "Pairwise agreement: for each task, the share of sample pairs with the same pass/fail, "
              "averaged over tasks. A model that always passes or always fails scores 100%. "
              "Task selection used the two earlier samples, so treat rates as descriptive, not unbiased."]
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/repeat_noise.json", "w"), indent=1)
    open("results/repeat_noise.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
