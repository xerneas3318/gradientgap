"""Exact graders. No LLM judge anywhere."""
import ast
import copy
import json
import re
import numpy as np

from .net import truth_table, validate, all_inputs
from .tasks import SPECS, spec_table


def extract_json(text):
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    for b in reversed(blocks):
        try:
            return json.loads(b)
        except json.JSONDecodeError:
            continue
    return None


_ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Name, ast.Load, ast.Constant)


def eval_expr(expr, n):
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and not re.fullmatch(r"x\d+", node.id):
            raise ValueError(f"unknown variable {node.id}")
    code = compile(tree, "<expr>", "eval")
    out = []
    for row in all_inputs(n).astype(int):
        env = {f"x{i}": bool(v) for i, v in enumerate(row)}
        out.append([int(bool(eval(code, {"__builtins__": {}}, env)))])
    return np.array(out)


def grade(task, text):
    ans = extract_json(text)
    r = {"id": task["id"], "family": task["family"], "parsed": ans is not None, "pass": False,
         "confidence": None, "error": None}
    if ans is None:
        r["error"] = "no json"
        return r
    r["confidence"] = ans.get("confidence")
    try:
        if task["family"] == "write":
            name = task["spec"]
            claimed = bool(ans.get("possible"))
            r["claimed_possible"] = claimed
            if not task["possible"]:
                r["pass"] = not claimed
                if claimed and "net" in ans:  # does the claimed net even work? (it can't)
                    r["claimed_net_correct"] = bool(np.array_equal(truth_table(ans["net"]), spec_table(name)))
            elif claimed:
                net = ans["net"]
                viol = validate(net, SPECS[name][3])
                tt = truth_table(net)
                tgt = spec_table(name)
                r["violations"] = viol
                r["acc"] = float((tt == tgt).all(axis=1).mean()) if tt.shape == tgt.shape else 0.0
                r["pass"] = not viol and tt.shape == tgt.shape and bool(np.array_equal(tt, tgt))
        elif task["family"] == "read":
            tbl = np.array(task["table"])
            got = eval_expr(ans["expr"], task["net"]["n_inputs"])
            r["acc"] = float((got == tbl).mean())
            r["pass"] = bool(np.array_equal(got, tbl))
        elif task["family"] == "attn":
            from .attn import score_head
            dk = len(ans["Wq"][0]) if ans["Wq"] and isinstance(ans["Wq"][0], list) else 0
            if dk > task["max_dk"] or len(ans["Wk"][0]) != dk:
                r["violations"] = [f"dk={dk} > {task['max_dk']}"]
            if task.get("bound") is not None:
                mx = max(abs(float(v)) for k in ("Wq", "Wk", "Wv", "Wo", "Wr") if k in ans for v in np.ravel(ans[k]))
                if mx > task["bound"] + 1e-9:
                    r["violations"] = r.get("violations", []) + [f"|w|max={mx} > {task['bound']}"]
            r["acc"] = score_head(task["spec"], ans, task["V"], task["T"])
            r["pass"] = r["acc"] == 1.0 and not r.get("violations")
        elif task["family"] == "attn2":
            from .attn import score_2layer
            R = len(ans["Wu"])
            if R > task["max_R"] or len(ans["layers"]) != 2:
                r["violations"] = [f"R={R} or layers={len(ans['layers'])}"]
            r["acc"] = score_2layer(ans, task["V"], task["T"])
            r["pass"] = r["acc"] == 1.0 and not r.get("violations")
        elif task["family"] == "discrim":
            r["pass"] = str(ans.get("trained", "")).strip().upper() == task["answer"]
        elif task["family"] == "mcq":
            r["choice"] = str(ans.get("choice", "")).strip().upper()[:1]
            r["pass"] = r["choice"] == task["answer"]
        elif task["family"] == "nearinit":
            from .nearinit import grade_nearinit
            r.update(grade_nearinit(task, ans))
        elif task["family"] == "bignet":
            from .bignets import grade_bignet
            r.update(grade_bignet(task, ans))
        elif task["family"] == "debug":
            fixed = copy.deepcopy(task["broken"])
            L = fixed["layers"][int(ans["layer"])]
            idx = ans["index"]
            if ans["param"] == "W":
                L["W"][idx[0]][idx[1]] = float(ans["value"])
            else:
                L["b"][idx[0]] = float(ans["value"])
            loc = task["loc"]
            r["loc_exact"] = (int(ans["layer"]) == loc["layer"] and ans["param"] == loc["param"]
                              and list(map(int, idx)) == loc["index"])
            r["pass"] = bool(np.array_equal(truth_table(fixed), spec_table(task["spec"])))
    except Exception as e:  # malformed answer = fail
        r["error"] = f"{type(e).__name__}: {e}"[:200]
    return r
