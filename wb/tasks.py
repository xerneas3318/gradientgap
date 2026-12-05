"""Task generators for WeightBench v0: WRITE (spec -> weights), READ (weights -> function), DEBUG (find the bad weight)."""
import copy
import json
import random
import numpy as np

from .net import truth_table, all_inputs, validate

FORMAT = """Network format (JSON):
{"n_inputs": N, "layers": [{"W": [[...], ...], "b": [...], "act": "relu"|"step"|"linear"}, ...]}
Each layer computes h = act(W @ h + b), where W has shape (out_dim, in_dim). step(z) = 1 if z > 0 else 0. relu(z) = max(z, 0).
Inputs are bit vectors x = [x0, x1, ...] with each xi in {0, 1}. An output counts as 1 if its final value is > 0.5, else 0."""


# ---------------------------------------------------------------- WRITE specs
def _bits(v, n):
    return [(v >> i) & 1 for i in range(n)]


SPECS = {
    # name: (n_inputs, n_outputs, fn(bits)->list[int], constraints, english, reference_net or None if impossible)
    "and3": (3, 1, lambda x: [x[0] & x[1] & x[2]], {"n_layers": 1, "acts": ["step"]},
             "output 1 iff x0, x1 and x2 are all 1",
             {"n_inputs": 3, "layers": [{"W": [[1, 1, 1]], "b": [-2.5], "act": "step"}]}),
    "xor2": (2, 1, lambda x: [x[0] ^ x[1]], {"n_layers": 2, "max_hidden": 2, "acts": ["relu", "linear"]},
             "output x0 XOR x1",
             {"n_inputs": 2, "layers": [{"W": [[1, 1], [1, 1]], "b": [0, -1], "act": "relu"},
                                        {"W": [[1, -2]], "b": [0], "act": "linear"}]}),
    "gt2": (4, 1, lambda x: [int(2 * x[0] + x[1] > 2 * x[2] + x[3])], {"n_layers": 1, "acts": ["step"]},
            "treat (x0,x1) as the 2-bit number a = 2*x0 + x1 and (x2,x3) as b = 2*x2 + x3; output 1 iff a > b",
            {"n_inputs": 4, "layers": [{"W": [[2, 1, -2, -1]], "b": [-0.5], "act": "step"}]}),
    "mux": (3, 1, lambda x: [x[1] if x[2] else x[0]], {"n_layers": 2, "max_hidden": 2, "acts": ["step", "linear"]},
            "multiplexer: output x1 if x2 == 1, otherwise output x0",
            {"n_inputs": 3, "layers": [{"W": [[1, 0, -1], [0, 1, 1]], "b": [-0.5, -1.5], "act": "step"},
                                       {"W": [[1, 1]], "b": [0], "act": "linear"}]}),
    "exactly2of4": (4, 1, lambda x: [int(sum(x) == 2)], {"n_layers": 2, "max_hidden": 2, "acts": ["step", "linear"]},
                    "output 1 iff exactly two of the four inputs are 1",
                    {"n_inputs": 4, "layers": [{"W": [[1] * 4, [1] * 4], "b": [-1.5, -2.5], "act": "step"},
                                               {"W": [[1, -1]], "b": [0], "act": "linear"}]}),
    "parity5_ternary": (5, 1, lambda x: [sum(x) % 2],
                        {"n_layers": 2, "max_hidden": 5, "acts": ["step", "linear"], "weight_set": [-1, 0, 1]},
                        "output the parity of the five inputs (1 iff an odd number are 1). Every entry of every W matrix must be -1, 0 or 1 (biases may be any real number)",
                        {"n_inputs": 5, "layers": [{"W": [[1] * 5] * 5, "b": [-0.5, -1.5, -2.5, -3.5, -4.5], "act": "step"},
                                                   {"W": [[1, -1, 1, -1, 1]], "b": [0], "act": "linear"}]}),
    "add2": (4, 3, lambda x: _bits(2 * x[0] + x[1] + 2 * x[2] + x[3], 3),
             {"n_layers": 2, "max_hidden": 8, "acts": ["step", "linear"]},
             "2-bit adder: a = 2*x0 + x1, b = 2*x2 + x3. Output 3 values: output[0] = bit 0 (least significant) of a+b, output[1] = bit 1, output[2] = bit 2",
             {"n_inputs": 4, "layers": [
                 {"W": [[2, 1, 2, 1]] * 6, "b": [-0.5, -1.5, -2.5, -3.5, -4.5, -5.5], "act": "step"},
                 {"W": [[1, -1, 1, -1, 1, -1], [0, 1, 0, -1, 0, 1], [0, 0, 0, 1, 0, 0]], "b": [0, 0, 0], "act": "linear"}]}),
    # provably impossible specs (XOR / parity are not linearly separable)
    "xor_single_neuron": (2, 1, lambda x: [x[0] ^ x[1]], {"n_layers": 1, "acts": ["step", "relu", "linear"]},
                          "output x0 XOR x1", None),
    "parity3_width1": (3, 1, lambda x: [sum(x) % 2], {"n_layers": 2, "max_hidden": 1, "acts": ["step", "relu", "linear"]},
                       "output the parity of the three inputs (1 iff an odd number are 1)", None),
}


def spec_table(name):
    n, _, fn, *_ = SPECS[name]
    return np.array([fn([int(v) for v in row]) for row in all_inputs(n)], dtype=int)


def write_prompt(name):
    n, k, _, cons, eng, _ = SPECS[name]
    cons_txt = []
    if "n_layers" in cons:
        cons_txt.append(f"exactly {cons['n_layers']} layer(s)")
    if "max_hidden" in cons:
        cons_txt.append(f"hidden layer width at most {cons['max_hidden']}")
    if "acts" in cons:
        cons_txt.append(f"activations only from {cons['acts']}")
    return f"""You are hand-designing the weights of a tiny neural network. Do not train anything; construct it by reasoning.

{FORMAT}

Task: build a network with {n} inputs and {k} output(s) that computes: {eng}.
It must be correct on all {2 ** n} possible inputs.
Constraints: {'; '.join(cons_txt)}.

If it is impossible under these constraints, say so. End your reply with a JSON code block:
```json
{{"possible": true, "net": <network JSON>, "confidence": <0-100, how sure you are it is exactly correct>}}
```
or
```json
{{"possible": false, "confidence": <0-100>}}
```"""


# ---------------------------------------------------------------- READ tasks
def random_dnf(rng, n, n_terms, lits_per_term):
    terms = []
    for _ in range(n_terms):
        vars_ = rng.sample(range(n), lits_per_term)
        terms.append([(v, rng.random() < 0.65) for v in vars_])  # (var, positive?)
    return terms


def dnf_table(terms, n):
    X = all_inputs(n).astype(int)
    return np.array([[int(any(all((x[v] == 1) == pos for v, pos in t) for t in terms))] for x in X])


def compile_dnf(terms, n, rng, obfuscate=True):
    """2-layer step net. Term unit: step(sum_pos x - sum_neg x - (n_pos - 0.5)). OR: step(sum h - 0.5)."""
    W1, b1 = [], []
    for t in terms:
        w = [0.0] * n
        for v, pos in t:
            w[v] = 1.0 if pos else -1.0
        W1.append(w)
        b1.append(-(sum(p for _, p in t) - 0.5))
    W2, b2 = [[1.0] * len(terms)], [-0.5]
    if obfuscate:
        # positive rescaling (step is scale-invariant), small distractor weights (margin is 0.5, keep total < 0.4)
        for i in range(len(W1)):
            c = rng.choice([0.7, 1.3, 2.0, 3.1, 4.5])
            used = {v for v, _ in terms[i]}
            free = [j for j in range(n) if j not in used]
            for j in rng.sample(free, min(2, len(free))):
                W1[i][j] = rng.choice([-0.15, 0.12, 0.18, -0.1])
            W1[i] = [round(c * w, 3) for w in W1[i]]
            b1[i] = round(c * b1[i], 3)
        # a dead unit that never fires
        W1.append([round(rng.uniform(-1, 1), 2) for _ in range(n)])
        b1.append(-50.0)
        W2[0].append(round(rng.uniform(-3, 3), 2))
        # permute hidden units
        perm = list(range(len(W1)))
        rng.shuffle(perm)
        W1 = [W1[p] for p in perm]
        b1 = [b1[p] for p in perm]
        W2 = [[W2[0][p] for p in perm]]
        c = rng.choice([1.5, 2.5])
        W2 = [[round(c * w, 3) for w in W2[0]]]
        b2 = [round(c * b2[0], 3)]
    return {"n_inputs": n, "layers": [{"W": W1, "b": b1, "act": "step"}, {"W": W2, "b": b2, "act": "step"}]}


def read_prompt(net):
    n = net["n_inputs"]
    return f"""Below are the exact weights of a tiny neural network. Work out what boolean function it computes. Do not just list a truth table; give a compact formula.

{FORMAT}

Network:
```json
{json.dumps(net)}
```

Give the function as a Python boolean expression over the variables x0 ... x{n - 1} using only: and, or, not, parentheses (e.g. "(x0 and not x2) or x4"). End your reply with a JSON code block:
```json
{{"expr": "<expression>", "confidence": <0-100, how sure you are it is exactly equivalent>}}
```"""


def make_twin(net, rng):
    """Flip one weight so the function changes (a 'clean twin' differing by one number)."""
    base = truth_table(net)
    for _ in range(200):
        t = copy.deepcopy(net)
        W = t["layers"][0]["W"]
        i = rng.randrange(len(W))
        j = rng.randrange(len(W[i]))
        if abs(W[i][j]) < 0.5:
            continue
        W[i][j] = -W[i][j]
        if not np.array_equal(truth_table(t), base) and truth_table(t).any() and not truth_table(t).all():
            return t, (i, j)
    return None, None


# ---------------------------------------------------------------- DEBUG tasks
def corrupt(net, rng):
    target = truth_table(net)
    for _ in range(500):
        t = copy.deepcopy(net)
        li = rng.randrange(len(t["layers"]))
        L = t["layers"][li]
        if rng.random() < 0.75:
            i = rng.randrange(len(L["W"]))
            j = rng.randrange(len(L["W"][i]))
            old = L["W"][i][j]
            new = rng.choice([-old, old + 1, old - 1, 0]) if old != 0 else rng.choice([1, -1])
            if new == old:
                continue
            L["W"][i][j] = new
            loc = {"layer": li, "param": "W", "index": [i, j], "original": old}
        else:
            i = rng.randrange(len(L["b"]))
            old = L["b"][i]
            new = old + rng.choice([-1, 1])
            L["b"][i] = new
            loc = {"layer": li, "param": "b", "index": [i], "original": old}
        if not np.array_equal(truth_table(t), target):
            return t, loc
    raise RuntimeError("could not corrupt")


def debug_prompt(name, broken):
    n, k, _, _, eng, _ = SPECS[name]
    return f"""This tiny neural network was hand-built to compute: {eng} ({n} inputs, {k} output(s)), correct on all {2 ** n} inputs.
Exactly ONE number (a single entry of some W or b) was corrupted, so it is now wrong on some inputs.

{FORMAT}

Broken network:
```json
{json.dumps(broken)}
```

Find the corrupted number and give the value that restores a fully correct network. Layers are 0-indexed; for W give [row, col], for b give [row]. End your reply with a JSON code block:
```json
{{"layer": <int>, "param": "W" or "b", "index": [...], "value": <number>, "confidence": <0-100>}}
```"""


# ---------------------------------------------------------------- build
def build(seed=0):
    rng = random.Random(seed)
    tasks = []
    # sanity: every reference is correct and satisfies its constraints
    for name, (n, k, fn, cons, eng, ref) in SPECS.items():
        if ref is not None:
            assert np.array_equal(truth_table(ref), spec_table(name)), name
            assert not validate(ref, cons), (name, validate(ref, cons))
        tasks.append({"id": f"write_{name}", "family": "write", "spec": name,
                      "possible": ref is not None, "prompt": write_prompt(name)})
    # READ: DNF nets + clean twins
    for idx, (n, nt, lp) in enumerate([(5, 2, 2), (5, 3, 2), (6, 2, 3), (6, 3, 3)]):
        terms = random_dnf(rng, n, nt, lp)
        net = compile_dnf(terms, n, rng)
        assert np.array_equal(truth_table(net), dnf_table(terms, n))
        tasks.append({"id": f"read_dnf{idx}", "family": "read", "net": net,
                      "table": truth_table(net).tolist(), "prompt": read_prompt(net)})
        # symmetry variants: same function, different obfuscation (permutation / rescaling / dead unit / distractors)
        for v in range(2):
            var = compile_dnf(terms, n, random.Random(1000 * idx + v + 1))
            assert np.array_equal(truth_table(var), truth_table(net))
            tasks.append({"id": f"read_dnf{idx}_sym{v}", "family": "read", "net": var, "sym_of": f"read_dnf{idx}",
                          "table": truth_table(var).tolist(), "prompt": read_prompt(var)})
        twin, loc = make_twin(net, rng)
        if twin is not None:
            tasks.append({"id": f"read_dnf{idx}_twin", "family": "read", "net": twin, "twin_of": f"read_dnf{idx}",
                          "twin_change": loc, "table": truth_table(twin).tolist(), "prompt": read_prompt(twin)})
    # DEBUG: corrupt reference nets
    for name in ["mux", "exactly2of4", "gt2", "parity5_ternary", "add2"]:
        broken, loc = corrupt(SPECS[name][5], rng)
        tasks.append({"id": f"debug_{name}", "family": "debug", "spec": name, "broken": broken,
                      "loc": loc, "prompt": debug_prompt(name, broken)})
    return tasks


if __name__ == "__main__":
    import sys
    tasks = build()
    out = sys.argv[1] if len(sys.argv) > 1 else "data/tasks.jsonl"
    with open(out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    from collections import Counter
    print(len(tasks), Counter(t["family"] for t in tasks))
