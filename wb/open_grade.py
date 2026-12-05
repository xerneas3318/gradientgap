"""Grade runs_open/<model>/*.txt and write runs_open/results.jsonl plus a summary table.

usage: python3 -m wb.open_grade
"""
import json
import os

from .grade import grade
from . import hard  # noqa: F401

GROUPS = [("textbook", ["data/tasks.jsonl"]),
          ("old hand-built", ["data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl"]),
          ("padded twin", ["data/tasks_twins.jsonl"], "twin_local"),
          ("distributed twin", ["data/tasks_twins.jsonl"], "twin_dist"),
          ("trained", ["data/tasks_trained_matched.jsonl"])]


def main(root="runs_open"):
    models = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    rows = []
    for m in models:
        for g in GROUPS:
            tasks = [json.loads(l) for f in g[1] for l in open(f)]
            if len(g) > 2:
                tasks = [t for t in tasks if t.get("style") == g[2]]
            for t in tasks:
                p = os.path.join(root, m, t["id"] + ".txt")
                if not os.path.exists(p):
                    continue
                r = grade(t, open(p).read())
                r.update(model=m, group=g[0])
                rows.append(r)
    with open(os.path.join(root, "results.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lines = ["| model | " + " | ".join(g[0] for g in GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    for m in models:
        cells = []
        for g in GROUPS:
            rs = [r for r in rows if r["model"] == m and r["group"] == g[0]]
            accs = [r.get("acc") if r.get("acc") is not None else float(r["pass"]) for r in rs]
            acc = sum(accs) / len(accs) if accs else 0
            cells.append(f"{sum(r['pass'] for r in rs)}/{len(rs)} ({acc:.2f})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    open(os.path.join(root, "summary.md"), "w").write(
        "Pass count per group, mean accuracy in parentheses (no json counts as 0).\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
