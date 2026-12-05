"""Multiple-choice reading: same nets, pick the true formula among 4 options.

near : 3 near-miss decoys (flip one literal's sign, swap one variable, drop one clause)
easy : 3 random formulas with the same shape (same clause count and clause sizes)
Every decoy's truth table differs from f and from the other options (checked by enumeration).
The answer position is shuffled per task and recorded.
"""
import json
import random
import sys

import numpy as np

from .decoder6 import decode6
from .net import all_inputs
from .tasks import FORMAT

LETTERS = "ABCD"


def fmt(clauses):
    cs = sorted({tuple(sorted(c)) for c in clauses})
    return " or ".join("(" + " and ".join(f"x{v}" if p else f"not x{v}" for v, p in c) + ")" for c in cs)


def table(clauses, n):
    X = all_inputs(n).astype(int)
    return tuple(int(any(all((x[v] == 1) == p for v, p in c) for c in clauses)) for x in X)


def near_decoys(cl, n, rng):
    out = []
    i = rng.randrange(len(cl)); j = rng.randrange(len(cl[i]))
    d = [list(c) for c in cl]; v, p = d[i][j]; d[i][j] = (v, not p); out.append(d)            # flip a literal
    i = rng.randrange(len(cl)); j = rng.randrange(len(cl[i]))
    used = {v for v, _ in cl[i]}; free = [v for v in range(n) if v not in used]
    d = [list(c) for c in cl]; v, p = d[i][j]; d[i][j] = (rng.choice(free), p); out.append(d)  # swap a variable
    i = rng.randrange(len(cl)); d = [list(c) for k, c in enumerate(cl) if k != i]; out.append(d)  # drop a clause
    return out


def one_edit(cl, n, rng):
    kind = rng.choice(["flip", "swap", "drop"] if len(cl) > 2 else ["flip", "swap"])
    d = [list(c) for c in cl]
    i = rng.randrange(len(d)); j = rng.randrange(len(d[i]))
    if kind == "flip":
        v, p = d[i][j]; d[i][j] = (v, not p)
    elif kind == "swap":
        used = {v for v, _ in d[i]}; v, p = d[i][j]; d[i][j] = (rng.choice([u for u in range(n) if u not in used]), p)
    else:
        d.pop(i)
    return d


def sym_decoys(cl, n, rng):
    """Symmetric near-miss: a hidden base B is one edit from the truth; the 3 decoys are other one-edit
    variants of B. All 4 options are one edit from B, so the truth is not the 'center' of the options."""
    base = one_edit(cl, n, rng)
    return [one_edit(base, n, rng) for _ in range(3)]


def easy_decoys(cl, n, rng):
    out = []
    for _ in range(3):
        d = []
        for c in cl:
            vs = rng.sample(range(n), len(c)); d.append([(v, rng.random() < 0.65) for v in vs])
        out.append(d)
    return out


def prompt(net, options):
    n = net["n_inputs"]
    opts = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(options))
    return f"""Below are the exact weights of a tiny neural network. Exactly one of the four formulas below is the boolean function it computes (equal on all {2 ** n} inputs). Which one?

{FORMAT}

Network:
```json
{json.dumps(net)}
```

Options (variables x0 ... x{n - 1}):
{opts}

End your reply with a JSON code block:
```json
{{"choice": "A" | "B" | "C" | "D", "confidence": <0-100>}}
```"""


def make(net, cl, n, kind, rng, tid, style, pos):
    truth = table(cl, n)
    for _ in range(200):
        ds = {"near": near_decoys, "easy": easy_decoys, "sym": sym_decoys}[kind](cl, n, rng)
        tabs = [table(d, n) for d in ds]
        if len(set(tabs + [truth])) == 4:
            break
    else:
        raise RuntimeError(tid)
    opts = [fmt(cl)] + [fmt(d) for d in ds]
    rest = [1, 2, 3]; rng.shuffle(rest)
    order = rest[:pos] + [0] + rest[pos:]          # true formula lands at position pos
    shown = [opts[k] for k in order]
    ans = LETTERS[pos]
    return {"id": f"mcq_{kind}_{tid}", "family": "mcq", "kind": kind, "style": style, "answer": ans,
            "options": shown, "prompt": prompt(net, shown)}


def build(seed=29):
    rng = random.Random(seed)
    hand = {}
    for f in ["data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl"]:
        for l in open(f):
            t = json.loads(l); hand[t["pair"]] = t
    twins = {json.loads(l)["pair"]: json.loads(l) for l in open("data/tasks_twins.jsonl") if '"twin_local"' in l}
    out = []
    for l in open("data/tasks_trained_matched.jsonl"):
        t = json.loads(l); n = t["net"]["n_inputs"]
        tt, cl = decode6(hand[t["id"]]["net"])
        assert np.array_equal(tt, np.array(t["table"])) and table(cl, n) == tuple(np.array(t["table"])[:, 0])
        for kind in ("near", "easy"):
            out.append(make(t["net"], cl, n, kind, rng, t["id"], "trained", len(out) % 4))
        out.append(make(twins[t["id"]]["net"], cl, n, "near", rng, "twin_" + t["id"], "twin_local", len(out) % 4))
    return out


if __name__ == "__main__":
    T = build()
    with open(sys.argv[1], "w") as f:
        for t in T:
            f.write(json.dumps(t) + "\n")
    from collections import Counter
    print(len(T), Counter((t["style"], t["kind"]) for t in T), Counter(t["answer"] for t in T))
