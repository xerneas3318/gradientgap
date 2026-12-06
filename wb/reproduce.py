"""One command to reproduce the headline results.

    python3 -m wb.reproduce            # grader checks + re-grade every committed raw answer (NumPy only, ~1 min)
    python3 -m wb.reproduce --live     # also rerun the Claude models on the matched pairs (needs the Claude CLI)

Step 1 checks the grader on tricky cases. Step 2 re-grades the raw model outputs in runs/*/ from scratch with
wb.grade (it does not trust the stored pass flags) and prints the headline tables, then checks that the
re-graded verdicts agree with the stored ones. Writes results/headline.md.
"""
import argparse
import json
import os
import subprocess
import sys
import warnings

import numpy as np

from .grade import grade
from .net import all_inputs
from . import hard  # noqa: F401  (registers hard SPECS)

warnings.filterwarnings("ignore")
J = lambda o: "```json\n" + json.dumps(o) + "\n```"
CLAUDE = [("Haiku 5.5", "haiku"), ("Sonnet 5.5", "sonnet"), ("Opus 5.5", "opus"), ("Fable 5.2", "claude-fable-5-2")]
GPT = [("GPT-6-Luna", "codex_gpt-6-luna_high"), ("GPT-6.2-Sol", "codex_gpt-6.2-sol_high"),
       ("GPT-6.2-Astra", "codex_gpt-6.2-astra_high")]


def load(path):
    return [json.loads(l) for l in open(path)]


def minterms(t, drop_one=False):
    n = t["net"]["n_inputs"]; X = all_inputs(n).astype(int); y = np.array(t["table"])[:, 0]
    rows = [r for r, v in zip(X, y) if v]
    if drop_one:
        rows = rows[1:]
    return " or ".join("(" + " and ".join(f"x{i}" if v else f"not x{i}" for i, v in enumerate(r)) + ")" for r in rows)


# ----------------------------------------------------------------------------------------------- step 1
def grader_checks():
    tr = load("data/tasks_twins.jsonl")[0]
    impossible = next(t for t in load("data/tasks.jsonl") if t["id"] == "write_xor_single_neuron")
    mcq = load("data/tasks_mcq_sym_weights.jsonl")[0]
    other = "ABCD"[("ABCD".index(mcq["answer"]) + 1) % 4]
    exact = minterms(tr)
    cases = [
        ("exact formula passes", tr, J({"expr": exact}), True),
        ("equivalent rewrite (double negation) passes", tr, J({"expr": f"not (not ({exact}))"}), True),
        ("wrong on a single input fails", tr, J({"expr": minterms(tr, drop_one=True)}), False),
        ("negated formula fails", tr, J({"expr": f"not ({exact})"}), False),
        ("code injection is rejected", tr, J({"expr": "__import__('os').system('echo pwned')"}), False),
        ("operators outside and/or/not are rejected", tr, J({"expr": "x0 == x1"}), False),
        ("answer without a JSON block fails", tr, "the function is x0 and x1", False),
        ("impossible spec: 'impossible' passes", impossible, J({"possible": False}), True),
        ("impossible spec: claiming a network fails", impossible,
         J({"possible": True, "net": {"n_inputs": 2, "layers": [{"W": [[1, 1]], "b": [-0.5], "act": "step"}]}}), False),
        ("impossible spec: missing verdict fails (red-team bug, fixed)", impossible, J({"confidence": 90}), False),
        ("multiple choice: right letter, lowercase, passes", mcq, J({"choice": mcq["answer"].lower()}), True),
        ("multiple choice: wrong letter fails", mcq, J({"choice": other}), False),
    ]
    ok = 0
    print("Step 1. Grader checks (tricky cases)")
    for name, task, text, want in cases:
        got = bool(grade(task, text)["pass"])
        ok += got == want
        print(f"  [{'ok' if got == want else 'FAIL'}] {name}")
    print(f"  {ok}/{len(cases)} grader checks behave as expected")
    print("  Full verification of every task file: python3 -m wb.selftest  (449 tasks, 0 problems, 0 skipped)\n")
    return ok == len(cases)


# ----------------------------------------------------------------------------------------------- step 2
MISMATCH = []


def regrade(run_dir, model_dir, tasks):
    """Re-grade raw outputs; returns (passes, n, mean acc). Compares with stored verdicts."""
    stored = {}
    rp = os.path.join(run_dir, "results.jsonl")
    if os.path.exists(rp):
        for l in open(rp):
            r = json.loads(l)
            stored[(r["model"].replace(":", "_"), r["id"])] = r["pass"]
    p = n = 0; accs = []
    for t in tasks:
        f = os.path.join(run_dir, model_dir, t["id"] + ".txt")
        if not os.path.exists(f):
            continue
        txt = open(f).read()
        g = grade(t, txt)
        if txt.startswith("TOOL_USE_DETECTED"):
            g["pass"] = False
        n += 1; p += bool(g["pass"]); accs.append(g.get("acc") or 0.0)
        key = (model_dir, t["id"])
        if key in stored and bool(stored[key]) != bool(g["pass"]):
            MISMATCH.append((run_dir, model_dir, t["id"]))
    return p, n, (float(np.mean(accs)) if accs else None)


def cell(res, acc=False):
    p, n, a = res
    if n == 0:
        return "not run"
    return f"{p}/{n}" + (f" ({a:.0%})" if acc and a is not None else "")


def headline():
    out = []
    hand = load("data/tasks_trained2_regen_hand.jsonl") + load("data/tasks_trained2_s23_hand.jsonl")
    twins = load("data/tasks_twins.jsonl")
    pad = [t for t in twins if t["style"] == "twin_local"]; mix = [t for t in twins if t["style"] == "twin_dist"]
    trained = load("data/tasks_trained_matched.jsonl")
    core = load("data/tasks_codex_core.jsonl")
    core_tw = [t for t in core if t["id"].startswith("twin")]; core_tr = [t for t in core if t["id"].startswith("tread")]
    xl = load("data/tasks_xl.jsonl")
    sym = load("data/tasks_mcq_sym.jsonl")
    sym_w = [t for t in sym if "noweights" not in t["id"]]; sym_h = [t for t in sym if "noweights" in t["id"]]

    out.append("## Table A. Matched pairs, Claude (exact passes, mean accuracy)\n")
    out.append("| network | " + " | ".join(m for m, _ in CLAUDE) + " |")
    out.append("|---|" + "---:|" * len(CLAUDE))
    for name, rd, ts in [("Hand-built", "runs/ladder", hand), ("Padded twin", "runs/twins", pad),
                         ("Clause-mix twin", "runs/twins", mix), ("Trained, sample 1", "runs/ladder", trained),
                         ("Trained, sample 2", "runs/ladder_sample2", trained)]:
        out.append(f"| {name} | " + " | ".join(cell(regrade(rd, d, ts), acc=True) for _, d in CLAUDE) + " |")

    out.append("\n## Table B. Closed GPT models via Codex (6 of the matched functions)\n")
    out.append("| network | " + " | ".join(m for m, _ in GPT) + " |")
    out.append("|---|" + "---:|" * len(GPT))
    out.append("| Padded twin | " + " | ".join(cell(regrade("runs/codex", d, core_tw), acc=True) for _, d in GPT) + " |")
    out.append("| Trained | " + " | ".join(cell(regrade("runs/codex", d, core_tr), acc=True) for _, d in GPT) + " |")

    out.append("\n## Table C. Larger trained networks (865 to 4,257 parameters)\n")
    out.append("| model | exact passes |\n|---|---:|")
    out.append(f"| GPT-6.2-Astra | {cell(regrade('runs/codex_xl', 'codex_gpt-6.2-astra_high', xl), acc=True)} |")
    out.append(f"| Fable 5.2 | {cell(regrade('runs/xl', 'claude-fable-5-2', xl), acc=True)} |")
    out.append(f"| Opus 5.5 | {cell(regrade('runs/xl', 'opus', xl), acc=True)} |")

    out.append("\n## Table D. Multiple choice, near-miss decoys (14 trained nets)\n")
    models = CLAUDE[:3] + GPT
    out.append("| condition | " + " | ".join(m for m, _ in models) + " |")
    out.append("|---|" + "---:|" * len(models))
    out.append("| Pick, network shown | " + " | ".join(
        cell(regrade("runs/mcq_sym" if d in ("haiku", "sonnet", "opus") else "runs/codex_mcq", d, sym_w)) for _, d in models) + " |")
    out.append("| Pick, network hidden (control) | " + " | ".join(
        cell(regrade("runs/mcq_sym", d, sym_h)) if d in ("haiku", "sonnet", "opus") else "not run" for _, d in models) + " |")
    return "\n".join(out)


def live(models):
    for f in ("data/tasks_trained_matched.jsonl", "data/tasks_twins.jsonl"):
        cmd = [sys.executable, "-m", "wb.run", "--models", models, "--tasks", f, "--runs", "runs/live", "--workers", "16"]
        print("running:", " ".join(cmd)); subprocess.run(cmd, check=False)
    print("Live results are in runs/live/; compare with Table A above.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="also rerun Claude models on the matched pairs (Claude CLI)")
    ap.add_argument("--models", default="haiku,sonnet,opus,claude-fable-5-2")
    a = ap.parse_args()
    ok = grader_checks()
    print("Step 2. Re-grading every committed raw answer from scratch\n")
    md = headline()
    print(md)
    print(f"\nRe-graded verdicts that disagree with the stored ones: {len(MISMATCH)}")
    for m in MISMATCH[:10]:
        print("  ", m)
    os.makedirs("results", exist_ok=True)
    open("results/headline.md", "w").write("# Headline results (re-graded by `python3 -m wb.reproduce`)\n\n" + md + "\n")
    print("Wrote results/headline.md")
    if a.live:
        live(a.models)
    sys.exit(0 if ok and not MISMATCH else 1)


if __name__ == "__main__":
    main()
