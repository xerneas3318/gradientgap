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
          ("trained", ["data/tasks_trained_matched.jsonl"]),
          ("nearinit", ["data/tasks_nearinit.jsonl"]),
          # multiple choice tier: (kind, style) filters
          ("mcq easy", ["data/tasks_mcq.jsonl"], ("easy", "trained")),
          ("mcq easy noweights", ["data/tasks_mcq_noweights.jsonl"], ("easy", "noweights")),
          ("mcq sym", ["data/tasks_mcq_sym.jsonl"], ("sym", "trained")),
          ("mcq sym noweights", ["data/tasks_mcq_sym.jsonl"], ("sym", "noweights")),
          ("mcq near", ["data/tasks_mcq.jsonl"], ("near", "trained")),
          ("mcq near twin", ["data/tasks_mcq.jsonl"], ("near", "twin_local")),
          ("mcq near noweights", ["data/tasks_mcq_noweights.jsonl"], ("near", "noweights"))]


def keep(t, f):
    if isinstance(f, tuple):
        return (t.get("kind"), t.get("style")) == f
    return t.get("style") == f


def truncated(root, m):
    """Task ids whose generation stopped at max_tokens, from _meta.jsonl (only logged for newer runs)."""
    p = os.path.join(root, m, "_meta.jsonl")
    if not os.path.exists(p):
        return set()
    return {k for l in open(p) for k, v in json.loads(l).get("finish", {}).items() if v == "length"}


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


def main(root="runs_open"):
    models = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    rows = []
    for m in models:
        trunc = truncated(root, m)
        for g in GROUPS:
            tasks = [json.loads(l) for f in g[1] for l in open(f)]
            if len(g) > 2:
                tasks = [t for t in tasks if keep(t, g[2])]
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
                if t["id"] in trunc:
                    r["truncated"] = True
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
        "Pass count per group, mean accuracy in parentheses (no json counts as 0, including replies cut off at max_tokens; truncated rows are flagged in results.jsonl when _meta.jsonl logs finish_reason). "
        "Replies ending in a bare unfenced JSON object are graded on that object (flag unfenced in results.jsonl).\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
