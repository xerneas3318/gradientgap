"""Prompt and question variants on the 14 trained matched nets (issues #16, #18, #19).

#18 thresh   : the answer may also use weighted-threshold atoms like (2*x0 + x3 - x5 >= 2). Family read_thresh.
#19 hint     : the prompt states how many clauses the function has.            Family read.
#19 example  : one fully solved trained net (a different function) is shown.   Family read.
#19 compose  : the prompt asks to find the units that matter, then compose.    Family read.
#16 support  : "which inputs does the output depend on?" Answer: list of indices. Family support.

usage: python3 -m wb.variants   (writes data/tasks_variants.jsonl)
"""
import json

import numpy as np

from .decoder6 import decode6

SRC = "data/tasks_trained_matched.jsonl"
HAND = ("data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl")
EXAMPLE_ID = "tread_n10_t4_h32"  # used as the worked example in #19, so excluded from that variant


def hand_twin(tid):
    hid = tid.replace("tread_", "hread_match_")
    for f in HAND:
        for l in open(f):
            t = json.loads(l)
            if t["id"] == hid:
                return t
    raise KeyError(hid)


def clauses_expr(tid):
    tbl, clauses = decode6(hand_twin(tid)["net"])
    expr = " or ".join("(" + " and ".join(f"x{v}" if p else f"not x{v}" for v, p in c) + ")" for c in clauses)
    return expr, len(clauses), tbl


def split(prompt):
    head, rest = prompt.split("Network:", 1)
    i = rest.index("```", rest.index("```json") + 7) + 3
    return head, "Network:" + rest[:i]


def support(table, n):
    y = np.array(table)[:, 0]
    idx = np.arange(2 ** n)
    # row order follows itertools.product([0, 1], repeat=n): x0 is the most significant bit
    return [i for i in range(n) if (y != y[idx ^ (1 << (n - 1 - i))]).any()]


def build():
    tasks = [json.loads(l) for l in open(SRC)]
    ex = next(t for t in tasks if t["id"] == EXAMPLE_ID)
    ex_expr, _, ex_tbl = clauses_expr(EXAMPLE_ID)
    assert np.array_equal(ex_tbl, np.array(ex["table"])), "worked example formula must be exact"
    _, ex_net = split(ex["prompt"])
    out = []
    for t in tasks:
        n = t["net"]["n_inputs"]
        last = f"x{n - 1}"
        head, net = split(t["prompt"])
        ans = (f"\n\nEnd your reply with a JSON code block:\n```json\n"
               f'{{"expr": "<expression>", "confidence": <0-100, how sure you are it is exactly equivalent>}}\n```')
        plain = f"\n\nGive the function as a Python boolean expression over the variables x0 ... {last} using only: and, or, not, parentheses (e.g. \"(x0 and not x2) or x4\")."
        base = {k: t[k] for k in ("net", "table")}
        # 18: threshold atoms allowed
        out.append(dict(base, id=t["id"] + "_thresh", family="read_thresh", variant="thresh", prompt=head + net + (
            f"\n\nGive the function as a Python expression over the variables x0 ... {last}. You may use and, or, not, "
            "parentheses, and weighted-threshold atoms of the form (a*x0 + b*x3 - c*x5 >= d) with numeric constants "
            "(+, -, * and the comparisons >=, >, <=, < are allowed inside an atom). Example: "
            "\"(2*x0 + x3 - x5 >= 2) or (x1 and not x4)\".") + ans))
        _, k, _ = clauses_expr(t["id"])
        # 19: hints
        out.append(dict(base, id=t["id"] + "_hint", family="read", variant="hint", prompt=head + net + plain + (
            f" Hint: the function can be written as an OR of exactly {k} AND-clauses of literals.") + ans))
        if t["id"] != EXAMPLE_ID:
            out.append(dict(base, id=t["id"] + "_example", family="read", variant="example", prompt=head + (
                "Here is a solved example of a different network trained the same way.\n\nExample " + ex_net +
                f"\n\nExample answer (exactly equivalent): {ex_expr}\n\nNow the network to solve.\n\n") + net + plain + ans))
        out.append(dict(base, id=t["id"] + "_compose", family="read", variant="compose", prompt=head + net + plain + (
            " Work in two steps: first find which hidden units matter and what input pattern each one detects; "
            "then combine them through the output layer into one formula.") + ans))
        # 16: support question
        sup = support(t["table"], n)
        out.append(dict(base, id=t["id"] + "_support", family="support", variant="support", support=sup, prompt=head + net + (
            f"\n\nQuestion: which inputs does the network's output actually depend on? An input matters if changing "
            f"only that input changes the output for at least one setting of the others. End your reply with a JSON code block:\n"
            f"```json\n{{\"inputs\": [<indices i of the inputs xi that matter, e.g. 0, 3, 7>], "
            f"\"confidence\": <0-100, how sure you are the set is exactly right>}}\n```")))
    return out


if __name__ == "__main__":
    T = build()
    with open("data/tasks_variants.jsonl", "w") as f:
        for t in T:
            f.write(json.dumps(t) + "\n")
    from collections import Counter
    print(len(T), Counter(t["variant"] for t in T))
