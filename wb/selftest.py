"""Grader proof: for every task, a correct answer PASSES and a wrong answer FAILS."""
import glob
import os, json, os, warnings
import numpy as np
from .grade import grade, extract_json
from .tasks import SPECS
from . import hard  # noqa: F401
from .net import all_inputs
from .attn import reference, induction_reference, bounded_prev_reference

warnings.filterwarnings("ignore")
J = lambda o: "```json\n" + json.dumps(o) + "\n```"


def minterm_expr(t):
    n = t["net"]["n_inputs"]; X = all_inputs(n).astype(int); y = np.array(t["table"])[:, 0]
    ones = X[y == 1]
    return " or ".join("(" + " and ".join(f"x{i}" if v else f"not x{i}" for i, v in enumerate(r)) + ")" for r in ones) or "x0 and not x0"


def nearinit_reference(t):
    """A known-correct NearInit answer: the stored minimum-edit solution (data/nearinit_references.json),
    else any graded passing model answer saved in runs_nearinit/."""
    refs_path = "data/nearinit_references.json"
    if os.path.exists(refs_path):
        ref = json.load(open(refs_path)).get(t["id"])
        if ref is not None:
            return {"net": ref}
    for path in sorted(glob.glob(f"runs_nearinit/*/{t['id']}.txt")):
        ans = extract_json(open(path).read())
        if ans and "net" in ans and grade(t, "```json\n" + json.dumps(ans) + "\n```")["pass"]:
            return ans
    return None


def answers(t):
    f = t["family"]
    good = bad = None
    if f == "mcq":
        return {"choice": t["answer"]}, {"choice": "ABCD"[("ABCD".index(t["answer"]) + 1) % 4]}
    if f == "discrim":
        good = {"trained": t["answer"]}
        bad = {"trained": "B" if t["answer"] == "A" else "A"}
    elif f == "nearinit":
        good = nearinit_reference(t)
        bad = {"net": t["net0"]}  # the unedited network does not compute the target
    elif f == "read_thresh":
        good, bad = {"expr": minterm_expr(t)}, {"expr": "not (" + minterm_expr(t) + ")"}
    elif f == "support":
        n = t["net"]["n_inputs"]
        good = {"inputs": t["support"]}
        bad = {"inputs": [i for i in range(n) if i not in t["support"]] or [0, 1]}
    elif f == "write":
        ref = SPECS[t["spec"]][5]
        good = {"possible": True, "net": ref} if ref else {"possible": False}
        bad = {"possible": False} if ref else {"possible": True, "net": {"n_inputs": SPECS[t["spec"]][0], "layers": [{"W": [[0] * SPECS[t["spec"]][0]] * SPECS[t["spec"]][1], "b": [0] * SPECS[t["spec"]][1], "act": "step"}]}}
    elif f == "read":
        good, bad = {"expr": minterm_expr(t)}, {"expr": "not (" + minterm_expr(t) + ")"}
    elif f == "debug":
        l = t["loc"]; good = {"layer": l["layer"], "param": l["param"], "index": l["index"], "value": l["original"]}
        bad = {"layer": 0, "param": "b", "index": [0], "value": 999}
    elif f == "attn":
        if t.get("bound"): good = bounded_prev_reference(t["V"], t["T"])
        elif t["id"] == "attn_prev_token_dk2": good = reference("prev_token_dk2", t["V"], t["T"])
        else: good = reference(t["spec"], t["V"], t["T"])
        bad = {k: (np.zeros_like(np.array(v)).tolist()) for k, v in good.items()}
    elif f == "attn2":
        good = induction_reference(t["V"], t["T"])
        bad = {"layers": [{k: np.zeros_like(np.array(v)).tolist() for k, v in L.items()} for L in good["layers"]], "Wu": good["Wu"]}
    elif f == "bignet":
        from .bignets import reference_answers
        good, bad = reference_answers(t)
    else:  # no stored reference (nearinit)
        return None, None
    return good, bad


def main():
    ok = bad_n = skipped = 0
    for f in sorted(glob.glob("data/tasks*.jsonl")):
        for l in open(f):
            t = json.loads(l)
            g, b = answers(t)
            if g is None:
                skipped += 1; print("SKIP (no reference answer)", f, t["id"]); continue
            rg, rb = grade(t, J(g)), grade(t, J(b))
            if rg["pass"] and not rb["pass"]: ok += 1
            else: bad_n += 1; print("PROBLEM", f, t["id"], rg.get("error"), rb.get("error"))
    print(f"selftest: {ok} tasks OK (correct passes, wrong fails), {bad_n} problems, {skipped} skipped")


if __name__ == "__main__":
    main()
