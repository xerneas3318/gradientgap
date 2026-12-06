"""Grade runs/open/<model>/*.txt and write runs/open/results.jsonl plus a summary table.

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
          ("trained", ["data/tasks_trained_matched.jsonl"]),
          ("nearinit", ["data/tasks_nearinit.jsonl"])]


def bare_json(text):
    """Fallback for replies that end with a bare JSON object instead of a fenced block."""
    tail = text.split("</think>")[-1]
    end = tail.rfind("}")
    for i, c in enumerate(tail):
        if c == "{" and end > i:
            try:
                json.loads(tail[i:end + 1])
                return tail[i:end + 1]
            except ValueError:
                continue
    return None


def main(root="runs/open"):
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
                text = open(p).read()
                r = grade(t, text)
                r["unfenced"] = False
                if r["error"] == "no json" and bare_json(text):
                    r = grade(t, "```json\n" + bare_json(text) + "\n```")
                    r["unfenced"] = True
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
            cell = f"{sum(r['pass'] for r in rs)}/{len(rs)} ({acc:.2f})"
            if g[0] == "nearinit":
                cell += f" exact {sum(r.get('acc') == 1.0 for r in rs)}, in budget {sum(bool(r.get('within_budget')) for r in rs)}"
            cells.append(cell)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    open(os.path.join(root, "summary.md"), "w").write(
        "Pass count per group, mean accuracy in parentheses (no json counts as 0). "
        "Replies ending in a bare unfenced JSON object are graded on that object (flag unfenced in results.jsonl).\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
