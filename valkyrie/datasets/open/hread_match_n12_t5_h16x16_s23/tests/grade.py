"""Valkyrie verifier for GradientGap read tasks.

Same logic as wb/grade.py (family "read"), stdlib only so it runs in a bare python image:
parse the answer JSON, check the expression only uses and/or/not/parens over x0..x{n-1},
evaluate it on every input, pass only if it matches the hidden truth table exactly.

Reads the hidden truth table from /tests/truth.json and the agent's answer from /app/answer.json.
Writes /logs/verifier/reward.json and /logs/verifier/details.json.
Paths can be overridden with GG_TESTS, GG_ANSWER, GG_OUT (used by the local check script).
"""
import ast
import itertools
import json
import os
import re
import sys

TESTS = os.environ.get("GG_TESTS", "/tests")
OUT = os.environ.get("GG_OUT", "/logs/verifier")
ANSWER = os.environ.get("GG_ANSWER", "/app/answer.json")
FALLBACKS = ["/logs/artifacts/app/answer.json", "/logs/artifacts/answer.json", "/logs/agent/answer.json"]

_ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Name, ast.Load, ast.Constant)


def extract_json(text):
    """Whole file as JSON, else the last ```json block (as wb/grade.py does)."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    for b in reversed(blocks):
        try:
            return json.loads(b)
        except json.JSONDecodeError:
            continue
    return None


def eval_expr(expr, n):
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and not re.fullmatch(r"x\d+", node.id):
            raise ValueError(f"unknown variable {node.id}")
    code = compile(tree, "<expr>", "eval")
    out = []
    for row in itertools.product([0, 1], repeat=n):
        env = {f"x{i}": bool(v) for i, v in enumerate(row)}
        out.append([int(bool(eval(code, {"__builtins__": {}}, env)))])
    return out


def find_answer():
    for p in [ANSWER, *([] if "GG_ANSWER" in os.environ else FALLBACKS)]:
        if os.path.isfile(p):
            return p
    if "GG_ANSWER" not in os.environ and os.path.isdir("/logs"):
        for root, _, files in os.walk("/logs"):
            if "answer.json" in files and "verifier" not in root:
                return os.path.join(root, "answer.json")
    return None


def grade(truth, text):
    r = {"id": truth["id"], "parsed": False, "pass": False, "acc": 0.0, "confidence": None, "error": None}
    ans = extract_json(text) if text is not None else None
    if ans is None:
        r["error"] = "no answer file" if text is None else "no json"
        return r
    r["parsed"] = True
    r["confidence"] = ans.get("confidence")
    try:
        got = eval_expr(ans["expr"], truth["n_inputs"])
        tbl = truth["table"]
        flat_got = [v for row in got for v in row]
        flat_tbl = [v for row in tbl for v in row]
        r["acc"] = sum(a == b for a, b in zip(flat_got, flat_tbl)) / len(flat_tbl)
        r["pass"] = flat_got == flat_tbl
    except Exception as e:  # malformed answer = fail
        r["error"] = f"{type(e).__name__}: {e}"[:200]
    return r


def main():
    with open(os.path.join(TESTS, "truth.json")) as f:
        truth = json.load(f)
    path = find_answer()
    text = None
    if path:
        with open(path, errors="replace") as f:
            text = f.read()
    r = grade(truth, text)
    r["answer_path"] = path
    reward = 1.0 if r["pass"] else 0.0
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "reward.json"), "w") as f:
        json.dump({"reward": reward, "accuracy": r["acc"]}, f)
    details = {
        "status": "success",
        "scores": {"reward": {"value": reward}, "accuracy": {"value": r["acc"]}},
        "metadata": {k: v for k, v in r.items() if v is not None},
    }
    with open(os.path.join(OUT, "details.json"), "w") as f:
        json.dump(details, f)
    print(json.dumps(r))


if __name__ == "__main__":
    sys.exit(main())
