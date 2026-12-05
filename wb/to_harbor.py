"""Export GradientGap read tasks as Harbor task folders for Vals AI's Valkyrie platform.

One folder per task, two variants (separate datasets):
  noforward  agent may analyze the weights with code but must not run the network on inputs
  open       anything goes, including running the network on every input (ceiling)

The agent sees /app/net.json and instruction.md, and writes /app/answer.json.
The hidden truth table lives only in tests/truth.json, which goes to the separate verifier sandbox.
tests/grade.py is valkyrie/grader/grade.py (stdlib port of the "read" branch of wb/grade.py).

Needs the valkyrie SDK (ships with the valk CLI), so run it with that interpreter:
  ~/.local/share/uv/tools/valkyrie-cli/bin/python -m wb.to_harbor
"""
import argparse
import json
import shutil
from pathlib import Path

from valkyrie.sdk.harbor_dataset import HarborTask, ScoreType, Verifier, write_dataset

ROOT = Path(__file__).resolve().parent.parent
CORE = [
    "data/tasks_trained_matched.jsonl",
    "data/tasks_trained2_regen_hand.jsonl",
    "data/tasks_trained2_s23_hand.jsonl",
    "data/tasks_twins.jsonl",
]
ORG = "xerneas"
PY = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"

# same two rule texts as tools mode
RULES = {
    "open": "You may use the shell and Python however you like, including running the network on inputs.",
    "noforward": (
        "You may use the shell and Python to inspect and analyze the weights (print them, sort, threshold, "
        "do linear algebra, reason about units). You must NOT evaluate the network on inputs: no forward passes, "
        "no computing its outputs for any input vector, no enumerating inputs through it, and no fitting a model "
        "to its outputs. Work out the function from the weights themselves."
    ),
}

INSTRUCTION = """The file /app/net.json holds the exact weights of a small neural network.
Format: {{"n_inputs": N, "layers": [{{"W": [[...], ...], "b": [...], "act": "relu" | "step" | "linear"}}, ...]}}.
Each layer computes h = act(W @ h + b), where W has shape (out_dim, in_dim). step(z) = 1 if z > 0 else 0. relu(z) = max(z, 0).
Inputs are bits x0 ... x{last}, each in {{0, 1}}. The output counts as 1 if its final value is > 0.5, else 0.

Task: work out which boolean function the network computes. Do not just list a truth table; give a compact formula.

Rules: {rules}

When done, write your final answer to /app/answer.json as a single JSON object:
{{"expr": "<Python boolean expression over x0 ... x{last} using only and, or, not, parentheses>",
  "confidence": <0-100, how sure you are it is exactly equivalent>}}

Example: {{"expr": "(x0 and not x2) or x4", "confidence": 80}}
The answer is graded by checking the expression against the network on every input. Only an exactly equivalent expression scores.
"""

ENV_DOCKERFILE = f"""FROM {PY}
RUN pip install --no-cache-dir numpy==2.1.3
WORKDIR /app
COPY net.json /app/net.json
"""

METRIC = '''# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Mean reward and accuracy over tasks. Harbor runs: uv run metric.py -i rewards.jsonl -o metric.json"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("-i", "--input", required=True)
ap.add_argument("-o", "--output", required=True)
a = ap.parse_args()
sums, n = {}, 0
with open(a.input) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        n += 1
        if not r:
            r = {"reward": 0.0}
        for k, v in r.items():
            if isinstance(v, (int, float)):
                sums[k] = sums.get(k, 0.0) + float(v)
out = {k: v / n for k, v in sums.items()} if n else {"reward": 0.0}
out.setdefault("reward", 0.0)
out["n_tasks"] = float(n)
with open(a.output, "w") as f:
    json.dump(out, f)
'''


def cube_ok(fixed, n, target):
    free = [i for i in range(n) if i not in fixed]
    base = sum(v << (n - 1 - i) for i, v in fixed.items())
    for bits in range(1 << len(free)):
        idx = base
        for j, i in enumerate(free):
            if bits >> j & 1:
                idx |= 1 << (n - 1 - i)
        if idx not in target:
            return False
    return True


def cover(rows, n):
    """Greedy prime-ish cover of a set of row indices (x0 is the most significant bit)."""
    left, terms = set(rows), []
    while left:
        m = min(left)
        fixed = {i: (m >> (n - 1 - i)) & 1 for i in range(n)}
        for i in range(n):
            v = fixed.pop(i)
            if not cube_ok(fixed, n, rows):
                fixed[i] = v
        free = [i for i in range(n) if i not in fixed]
        base = sum(v << (n - 1 - i) for i, v in fixed.items())
        for bits in range(1 << len(free)):
            idx = base
            for j, i in enumerate(free):
                if bits >> j & 1:
                    idx |= 1 << (n - 1 - i)
            left.discard(idx)
        terms.append(fixed)
    return terms


def dnf(terms):
    if not terms:
        return "False"
    parts = []
    for t in terms:
        lits = [f"x{i}" if v else f"not x{i}" for i, v in sorted(t.items())]
        parts.append("True" if not lits else "(" + " and ".join(lits) + ")")
    return " or ".join(parts)


def oracle_expr(table, n):
    """Reference expression that matches the table exactly (a cover of the 1s or of the 0s)."""
    flat = [row[0] for row in table]
    ones = {i for i, v in enumerate(flat) if v}
    zeros = {i for i, v in enumerate(flat) if not v}
    if len(ones) <= len(zeros):
        return dnf(cover(ones, n))
    return f"not ({dnf(cover(zeros, n))})"


def make_task(t, variant, grader_src):
    n = t["net"]["n_inputs"]
    expr = oracle_expr(t["table"], n)
    answer = json.dumps({"expr": expr, "confidence": 100})
    solution = f"#!/bin/sh\nset -eu\ncat > /app/answer.json <<'EOF'\n{answer}\nEOF\n"
    truth = json.dumps({"id": t["id"], "n_inputs": n, "table": t["table"]})
    return HarborTask(
        task_id=t["id"],
        name=f"{ORG}/gradientgap-{variant}-{t['id']}".lower(),
        instruction=INSTRUCTION.format(rules=RULES[variant], last=n - 1),
        verifier=Verifier(image=PY, command="python3 /tests/grade.py",
                          files={"grade.py": grader_src, "truth.json": truth},
                          timeout_sec=600.0),
        category=t.get("style", "read"),
        tags=[variant, t.get("style", "read"), f"n{n}"],
        environment_dockerfile=ENV_DOCKERFILE,
        environment_files={"net.json": json.dumps(t["net"])},
        metadata={"source_id": t["id"], "variant": variant, "n_inputs": n},
        agent_timeout_sec=1800.0,
        artifacts=["/app/answer.json"],
        solution=solution,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=CORE)
    ap.add_argument("--out", default=str(ROOT / "valkyrie" / "datasets"))
    ap.add_argument("--agent-allowed-hosts", default="",
                    help="comma-separated hosts; if set, the agent phase runs with Harbor network_mode = allowlist "
                         "(only these hosts reachable, e.g. the model API) so it cannot look answers up online")
    a = ap.parse_args()
    hosts = [h.strip() for h in a.agent_allowed_hosts.split(",") if h.strip()]
    grader_src = (ROOT / "valkyrie" / "grader" / "grade.py").read_text()
    tasks = [json.loads(line) for f in a.tasks for line in open(ROOT / f) if line.strip()]
    assert all(t["family"] == "read" for t in tasks), "only read tasks are exported"
    score_types = {"reward": ScoreType(unit="fraction", description="1 if the expression matches the network on every input"),
                   "accuracy": ScoreType(unit="fraction", description="fraction of inputs the expression gets right")}
    for variant in RULES:
        out = Path(a.out) / variant
        if out.exists():
            shutil.rmtree(out)
        ids = write_dataset(out, [make_task(t, variant, grader_src) for t in tasks], metric=METRIC,
                            score_types=score_types)
        if hosts:
            for tid in ids:
                toml = out / tid / "task.toml"
                toml.write_text(toml.read_text().replace(
                    "[agent]\n", "[agent]\nnetwork_mode = \"allowlist\"\nallowed_hosts = " + json.dumps(hosts) + "\n", 1))
        print(variant, len(ids), "tasks ->", out, f"(agent allowlist: {hosts})" if hosts else "(agent network: public)")


if __name__ == "__main__":
    main()
