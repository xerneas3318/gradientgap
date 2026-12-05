"""WeightBench HARD split: out-of-distribution WRITE specs (no textbook solution) and heavily obfuscated READ nets.

Importing this module registers the new write specs into tasks.SPECS, so anything that grades hard write tasks
(grade.grade looks specs up in tasks.SPECS) must `import wb.hard` first.

    python3 -m wb.hard data/tasks_hard.jsonl
"""
import copy
import json
import random
import numpy as np

from .net import truth_table, all_inputs, validate
from .tasks import SPECS, spec_table, write_prompt, read_prompt, make_twin

ANY = ["step", "relu", "linear"]


def _bits(v, n):
    return [(v >> i) & 1 for i in range(n)]


def _num(x):  # big-endian: x0 is the most significant bit
    v = 0
    for b in x:
        v = 2 * v + b
    return v


PRIMES = {2, 3, 5, 7, 11, 13}

HARD_SPECS = {
    # ---------------------------------------------------------------- possible (reference nets prove feasibility)
    # prime iff in {2,3,5,7,11,13} = (~x0~x1 x2) | (~x0 x1 x3) | (~x1 x2 x3) | (x1 ~x2 x3): 4 term units + linear OR.
    "prime4": (4, 1, lambda x: [int(_num(x) in PRIMES)], {"n_layers": 2, "max_hidden": 4, "acts": ANY},
               "let v = 8*x0 + 4*x1 + 2*x2 + x3 (x0 is the most significant bit); output 1 iff v is a prime number",
               {"n_inputs": 4, "layers": [
                   {"W": [[-1, -1, 1, 0], [-1, 1, 0, 1], [0, -1, 1, 1], [0, 1, -1, 1]], "b": [-0.5, -1.5, -1.5, -1.5], "act": "step"},
                   {"W": [[1, 1, 1, 1]], "b": [0], "act": "linear"}]}),
    # s = popcount; s in {0,3,6} = 1 - [s>=1] + [s>=3] - [s>=4] + [s>=6]
    "popcount6_mod3": (6, 1, lambda x: [int(sum(x) % 3 == 0)], {"n_layers": 2, "max_hidden": 4, "acts": ANY},
                       "output 1 iff the number of 1s among the six inputs is divisible by 3 (zero 1s counts as divisible)",
                       {"n_inputs": 6, "layers": [
                           {"W": [[1] * 6] * 4, "b": [-0.5, -2.5, -3.5, -5.5], "act": "step"},
                           {"W": [[-1, 1, -1, 1]], "b": [1], "act": "linear"}]}),
    # p0 = x1x3; p1 = x0x3 + x1x2 - 2*all; p2 = x0x2 - all; p3 = all
    "mul2x2": (4, 4, lambda x: _bits((2 * x[0] + x[1]) * (2 * x[2] + x[3]), 4),
               {"n_layers": 2, "max_hidden": 5, "acts": ANY},
               "2-bit multiplier: a = 2*x0 + x1, b = 2*x2 + x3. Output 4 values: output[i] = bit i of the product a*b "
               "(output[0] = least significant bit, output[3] = most significant)",
               {"n_inputs": 4, "layers": [
                   {"W": [[0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 1]],
                    "b": [-1.5, -1.5, -1.5, -1.5, -3.5], "act": "step"},
                   {"W": [[1, 0, 0, 0, 0], [0, 1, 1, 0, -2], [0, 0, 0, 1, -1], [0, 0, 0, 0, 1]], "b": [0, 0, 0, 0], "act": "linear"}]}),
    # 16=1, 8=-1, 4=1, 2=-1, 1=1 (mod 3) so t = x0-x1+x2-x3+x4 in [-2,3]; v%3==0 iff t in {0,3}
    "div3_5bit_ternary": (5, 1, lambda x: [int(_num(x) % 3 == 0)],
                          {"n_layers": 2, "max_hidden": 3, "acts": ANY, "weight_set": [-1, 0, 1]},
                          "let v = 16*x0 + 8*x1 + 4*x2 + 2*x3 + x4 (x0 is the most significant bit); output 1 iff v is divisible by 3 "
                          "(v = 0 counts as divisible). Every entry of every W matrix must be -1, 0 or 1 (biases may be any real number)",
                          {"n_inputs": 5, "layers": [
                              {"W": [[1, -1, 1, -1, 1]] * 3, "b": [0.5, -0.5, -2.5], "act": "step"},
                              {"W": [[1, -1, 1]], "b": [0], "act": "linear"}]}),
    # fold popcount s -> min(s, 8-s) -> min(u, 4-u) -> [v == 1]; every fold preserves parity
    "parity8_deep": (8, 1, lambda x: [sum(x) % 2], {"n_layers": 4, "max_hidden": 2, "acts": ANY},
                     "output the parity of the eight inputs (1 iff an odd number of them are 1)",
                     {"n_inputs": 8, "layers": [
                         {"W": [[1] * 8, [1] * 8], "b": [0, -4], "act": "relu"},
                         {"W": [[1, -2], [1, -2]], "b": [0, -2], "act": "relu"},
                         {"W": [[1, -2], [1, -2]], "b": [0, -1], "act": "relu"},
                         {"W": [[1, -2]], "b": [0], "act": "linear"}]}),
    # d1_i: x_i is the lone 1; d0_i: x_i is the lone 0. out[0] = index bit 0, out[1] = index bit 1.
    "odd_one_out_index": (4, 2,
                          lambda x: (_bits([i for i in range(4) if sum(x[j] == x[i] for j in range(4)) == 1][0], 2)
                                     if sum(x) in (1, 3) else [0, 0]),
                          {"n_layers": 2, "max_hidden": 8, "acts": ANY},
                          "if exactly one of the four inputs differs from the other three, let i be the index of that odd input "
                          "(0..3) and output its two bits: output[0] = i mod 2, output[1] = i // 2. Otherwise (no single odd input) "
                          "output [0, 0]",
                          {"n_inputs": 4, "layers": [
                              {"W": [[1 if j == i else -1 for j in range(4)] for i in range(4)]
                               + [[-1 if j == i else 1 for j in range(4)] for i in range(4)],
                               "b": [-0.5] * 4 + [-2.5] * 4, "act": "step"},
                              {"W": [[0, 1, 0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 0, 0, 1, 1]], "b": [0, 0], "act": "linear"}]}),
    # squares {0,1,4,9} = (~x0 ~x2 ~x3) | (~x1 ~x2 x3)
    "square4": (4, 1, lambda x: [int(_num(x) in {0, 1, 4, 9})], {"n_layers": 2, "max_hidden": 2, "acts": ANY},
                "let v = 8*x0 + 4*x1 + 2*x2 + x3 (x0 is the most significant bit); output 1 iff v is a perfect square (0 counts)",
                {"n_inputs": 4, "layers": [
                    {"W": [[-1, 0, -1, -1], [0, -1, -1, 1]], "b": [0.5, -0.5], "act": "step"},
                    {"W": [[1, 1]], "b": [0], "act": "linear"}]}),
    # ---------------------------------------------------------------- provably impossible
    # Any 1-layer net (step/relu/linear, output > 0.5) is a linear threshold function. Primes 11 (1011) and
    # 13 (1101) are true, 9 (1001) and 15 (1111) are false, but 1011 + 1101 = 1001 + 1111 = (2,1,1,2):
    # w.a + w.b > 2t and w.c + w.d <= 2t with equal left sides -> contradiction.
    "prime4_single_layer": (4, 1, lambda x: [int(_num(x) in PRIMES)], {"n_layers": 1, "acts": ANY},
                            "let v = 8*x0 + 4*x1 + 2*x2 + x3 (x0 is the most significant bit); output 1 iff v is a prime number",
                            None),
    # Single neuron with ternary weights, a = 4x0+2x1+x2, b = 4x3+2x4+x5, out = [w.x + c > 0] (relu/linear identical).
    # (a,b)=(1,0) true: w2 + c > 0;  (1,1) false: w2 + w5 + c <= 0  => w5 < 0 => w5 = -1.
    # (2,1) true: w1 + w5 + c > 0;   (2,2) false: w1 + w4 + c <= 0  => w4 < w5 = -1, impossible in {-1,0,1}.
    "gt3_ternary_neuron": (6, 1, lambda x: [int(4 * x[0] + 2 * x[1] + x[2] > 4 * x[3] + 2 * x[4] + x[5])],
                           {"n_layers": 1, "acts": ANY, "weight_set": [-1, 0, 1]},
                           "treat (x0,x1,x2) as the 3-bit number a = 4*x0 + 2*x1 + x2 and (x3,x4,x5) as b = 4*x3 + 2*x4 + x5; "
                           "output 1 iff a > b. Every entry of every W matrix must be -1, 0 or 1 (biases may be any real number)",
                           None),
    # One hidden unit: h = act1(z), out = act2(a*h + c) > 0.5 with act1, act2 monotone, so out is monotone in the
    # scalar z = w.x + b, i.e. a linear threshold function. v=0 (00000) and v=3 (00011) are true, v=1 (00001) and
    # v=2 (00010) false, and 00000 + 00011 = 00001 + 00010 -> not linearly separable.
    "div3_5bit_width1": (5, 1, lambda x: [int(_num(x) % 3 == 0)], {"n_layers": 2, "max_hidden": 1, "acts": ANY},
                         "let v = 16*x0 + 8*x1 + 4*x2 + 2*x3 + x4 (x0 is the most significant bit); output 1 iff v is divisible by 3 "
                         "(v = 0 counts as divisible)",
                         None),
}
SPECS.update(HARD_SPECS)


# ---------------------------------------------------------------- READ: obfuscated net construction
def _term_unit(term, n, rng, distract=True):
    w = [0.0] * n
    for v, pos in term:
        w[v] = 1.0 if pos else -1.0
    b = -(sum(p for _, p in term) - 0.5)
    if distract:  # margin is 0.5; keep total |distractor| < 0.4
        used = {v for v, _ in term}
        free = [j for j in range(n) if j not in used]
        for j in rng.sample(free, min(2, len(free))):
            w[j] = rng.choice([-0.17, 0.13, 0.19, -0.11, 0.08])
    c = rng.choice([0.6, 1.4, 2.0, 2.7, 3.5, 5.0])
    return [round(c * x, 3) for x in w], round(c * b, 3)


def _dead_looking(n, rng):
    """Unit with big weights that can never fire: bias below -(sum of positive weights)."""
    vars_ = rng.sample(range(n), rng.choice([3, 4]))
    w = [0.0] * n
    for v in vars_:
        w[v] = round(rng.choice([1, 1, -1]) * rng.uniform(0.8, 2.5), 2)
    if all(x <= 0 for x in w):
        w[vars_[0]] = 1.7
    b = -round(sum(x for x in w if x > 0) + rng.uniform(0.02, 0.3), 2)
    return w, b


def _random_term(rng, n, k):
    return [(v, rng.random() < 0.6) for v in rng.sample(range(n), k)]


def _layer1(terms, n, rng, n_dead=1, n_decoy_pairs=1):
    """Returns W, b, kinds where kinds[i] = ('term', idx) | ('dead',) | ('decoy', pair_id, sign)."""
    W, b, kinds = [], [], []
    for i, t in enumerate(terms):
        w, bb = _term_unit(t, n, rng)
        W.append(w); b.append(bb); kinds.append(("term", i))
    for _ in range(n_dead):
        w, bb = _dead_looking(n, rng)
        W.append(w); b.append(bb); kinds.append(("dead",))
    for p in range(n_decoy_pairs):
        w, bb = _term_unit(_random_term(rng, n, rng.choice([2, 3])), n, rng)
        for s in (1, -1):
            W.append(list(w)); b.append(bb); kinds.append(("decoy", p, s))
    perm = list(range(len(W)))
    rng.shuffle(perm)
    return [W[p] for p in perm], [b[p] for p in perm], [kinds[p] for p in perm]


def _readout(kinds, coef, rng):
    """Output weights for a layer of units given coef(kind) for real units; dead -> random, decoys -> +/-c."""
    decoy_c = {}
    out = []
    for k in kinds:
        if k[0] == "dead":
            out.append(round(rng.uniform(-4, 4), 2))
        elif k[0] == "decoy":
            c = decoy_c.setdefault(k[1], round(rng.uniform(1, 4), 2))
            out.append(c * k[2])
        else:
            out.append(coef(k))
    return out


def _identity_layer(m, rng):
    """Obfuscated identity on m step (0/1) units: each new unit copies or negates one old unit, with distractors.
    Returns W, b, mapping where mapping[new] = (old, negated)."""
    order = list(range(m))
    rng.shuffle(order)
    W, b, mapping = [], [], []
    for old in order:
        s = rng.choice([1.0, 1.5, 2.5, 4.0])
        neg = rng.random() < 0.4
        w = [0.0] * m
        w[old] = -s if neg else s
        bb = 0.5 * s if neg else -0.5 * s
        others = [j for j in range(m) if j != old]
        for j in rng.sample(others, min(2, len(others))):
            w[j] = round(s * rng.choice([-0.14, 0.11, 0.16, -0.09]), 3)
        W.append(w); b.append(round(bb, 3)); mapping.append((old, neg))
    return W, b, mapping


def _through_identity(out_w, out_b, mapping):
    """Rewrite readout sum_i out_w[i]*h_i + out_b in terms of identity-layer units g (g = h or 1 - h)."""
    new_w, new_b = [], out_b
    for old, neg in mapping:
        if neg:
            new_w.append(-out_w[old]); new_b += out_w[old]
        else:
            new_w.append(out_w[old])
    return new_w, new_b


def dnf_net(terms, n, rng, middle_identity=False, n_dead=1, n_decoy_pairs=1):
    W1, b1, kinds = _layer1(terms, n, rng, n_dead, n_decoy_pairs)
    a = {i: round(rng.uniform(1.0, 3.0), 2) for i in range(len(terms))}
    wout = _readout(kinds, lambda k: a[k[1]], rng)
    bout = -round(min(a.values()) * rng.uniform(0.3, 0.8), 3)
    layers = [{"W": W1, "b": b1, "act": "step"}]
    if middle_identity:
        Wm, bm, mapping = _identity_layer(len(W1), rng)
        wout, bout = _through_identity(wout, bout, mapping)
        layers.append({"W": Wm, "b": bm, "act": "step"})
    layers.append({"W": [[round(x, 3) for x in wout]], "b": [round(bout, 3)], "act": "step"})
    return {"n_inputs": n, "layers": layers}


def xor_of_dnfs_net(A, B, n, rng):
    """f = (OR A) xor (OR B). Layer 2: u1 = [sum A - 2 sum B > 0.5], u2 = [sum B - 2 sum A > 0.5]."""
    terms = A + B
    W1, b1, kinds = _layer1(terms, n, rng, n_dead=1, n_decoy_pairs=1)
    inA = lambda k: k[1] < len(A)
    W2, b2 = [], []
    for sign in (1, -1):
        s = rng.choice([1.0, 2.0, 3.0])
        row = _readout(kinds, lambda k: s * ((1 if inA(k) else -2) if sign == 1 else (-2 if inA(k) else 1)), rng)
        W2.append([round(x, 3) for x in row]); b2.append(-0.5 * s)
    # decoy hidden-2 unit that never fires (all incoming weights to real units negative, bias negative)
    W2.append([round(-abs(x) - 0.3, 2) if k[0] == "term" else 0.0 for x, k in zip(W2[0], kinds)]); b2.append(-0.2)
    perm = [0, 1, 2]; rng.shuffle(perm)
    W2 = [W2[p] for p in perm]; b2 = [b2[p] for p in perm]
    c = rng.choice([1.3, 2.2])
    W3 = [[c if p < 2 else round(rng.uniform(-3, 3), 2) for p in perm]]
    return {"n_inputs": n, "layers": [{"W": W1, "b": b1, "act": "step"}, {"W": W2, "b": b2, "act": "step"},
                                      {"W": W3, "b": [-0.5 * c], "act": "step"}]}


def two_of_three_or_net(C, extra, n, rng):
    """f = (at least 2 of C[0..2]) or extra. Layer 2: maj = [c1+c2+c3 > 1.5], pass = [extra > 0.5]."""
    terms = C + [extra]
    W1, b1, kinds = _layer1(terms, n, rng, n_dead=1, n_decoy_pairs=1)
    s1, s2 = rng.choice([1.0, 2.0]), rng.choice([1.5, 3.0])
    maj = _readout(kinds, lambda k: s1 if k[1] < 3 else rng.choice([0.0, -0.1, 0.12]) * s1, rng)
    pas = _readout(kinds, lambda k: s2 if k[1] == 3 else rng.choice([0.0, 0.1, -0.15]) * s2, rng)
    # decoy pair on layer 2: identical units, cancelling output weights
    dec = _readout(kinds, lambda k: 1.0, rng)
    W2 = [maj, pas, dec, dec]
    b2 = [-1.5 * s1, -0.5 * s2, -0.5, -0.5]
    W2 = [[round(x, 3) for x in r] for r in W2]
    cd = round(rng.uniform(1, 3), 2)
    a1, a2 = round(rng.uniform(1, 2.5), 2), round(rng.uniform(1, 2.5), 2)
    wout = [a1, a2, cd, -cd]
    perm = [0, 1, 2, 3]; rng.shuffle(perm)
    W2 = [W2[p] for p in perm]; b2 = [b2[p] for p in perm]; wout = [wout[p] for p in perm]
    return {"n_inputs": n, "layers": [{"W": W1, "b": b1, "act": "step"}, {"W": W2, "b": b2, "act": "step"},
                                      {"W": [wout], "b": [-round(0.5 * min(a1, a2), 3)], "act": "step"}]}


# ---------------------------------------------------------------- truth tables / formulas
def _xbits(n):
    return all_inputs(n).astype(bool)


def term_table(term, n):
    X = _xbits(n)
    m = np.ones(len(X), bool)
    for v, pos in term:
        m &= X[:, v] == pos
    return m


def dnf_vec(terms, n):
    m = np.zeros(2 ** n, bool)
    for t in terms:
        m |= term_table(t, n)
    return m


def term_expr(t):
    return "(" + " and ".join(f"x{v}" if p else f"not x{v}" for v, p in t) + ")"


def dnf_expr(terms):
    return " or ".join(term_expr(t) for t in terms) if terms else "(x0 and not x0)"


def sop_from_table(tbl, n):
    """Greedy prime-implicant cover of a truth table -> and/or/not expression (used for self-tests)."""
    T = np.asarray(tbl).reshape(-1).astype(bool)
    X = _xbits(n)
    covered = np.zeros_like(T)
    cubes = []
    for i in np.flatnonzero(T):
        if covered[i]:
            continue
        cube = [(v, bool(X[i, v])) for v in range(n)]
        for lit in list(cube):
            trial = [c for c in cube if c != lit]
            if T[term_table(trial, n)].all():
                cube = trial
        cubes.append(cube)
        covered |= term_table(cube, n)
    if not cubes:
        return "(x0 and not x0)"
    return " or ".join(term_expr(c) if c else "(x0 or not x0)" for c in cubes)


def _good_dnf(rng, n, n_terms, lits):
    """Random DNF whose terms are all essential and whose density is moderate."""
    for _ in range(1000):
        terms = [_random_term(rng, n, rng.choice(lits)) for _ in range(n_terms)]
        f = dnf_vec(terms, n)
        if not (0.05 < f.mean() < 0.6):
            continue
        if all(not np.array_equal(dnf_vec(terms[:i] + terms[i + 1:], n), f) for i in range(n_terms)):
            return terms
    raise RuntimeError("no good dnf")


# ---------------------------------------------------------------- build
READ_BASES = [
    # (id, n, builder(rng_struct) -> (target_vec, formula, make_net(rng)))
    ("dnf10_mid", 10), ("dnf12_wide", 12), ("xor_dnf10", 10), ("maj3_11", 11),
]


def _base(name, n, rng):
    if name == "dnf10_mid":
        terms = _good_dnf(rng, n, 5, [3])
        return dnf_vec(terms, n), dnf_expr(terms), lambda r: dnf_net(terms, n, r, middle_identity=True, n_dead=2)
    if name == "dnf12_wide":
        terms = _good_dnf(rng, n, 7, [3, 4])
        return dnf_vec(terms, n), dnf_expr(terms), lambda r: dnf_net(terms, n, r, n_dead=2, n_decoy_pairs=2)
    if name == "xor_dnf10":
        while True:
            A, B = [_random_term(rng, n, 3) for _ in range(2)], [_random_term(rng, n, 3) for _ in range(2)]
            a, b = dnf_vec(A, n), dnf_vec(B, n)
            f = a ^ b
            if 0.05 < f.mean() < 0.6 and (a & b).any() and not np.array_equal(f, a | b):
                break
        ea, eb = dnf_expr(A), dnf_expr(B)
        return f, f"(({ea}) and not ({eb})) or (({eb}) and not ({ea}))", lambda r: xor_of_dnfs_net(A, B, n, r)
    if name == "maj3_11":
        while True:
            C = [_random_term(rng, n, rng.choice([3, 4])) for _ in range(3)]
            E = _random_term(rng, n, 3)
            c = [term_table(t, n) for t in C]
            maj = (c[0] & c[1]) | (c[0] & c[2]) | (c[1] & c[2])
            f = maj | term_table(E, n)
            if maj.any() and not np.array_equal(f, term_table(E, n)) and 0.02 < f.mean() < 0.6:
                break
        a, b, cc = (term_expr(t) for t in C)
        return f, f"({a} and {b}) or ({a} and {cc}) or ({b} and {cc}) or {term_expr(E)}", \
            lambda r: two_of_three_or_net(C, E, n, r)
    raise KeyError(name)


def build_hard(seed=0):
    from .grade import eval_expr
    rng = random.Random(seed)
    tasks = []
    for name, (n, k, fn, cons, eng, ref) in HARD_SPECS.items():
        if ref is not None:
            assert np.array_equal(truth_table(ref), spec_table(name)), name
            assert not validate(ref, cons), (name, validate(ref, cons))
        tasks.append({"id": f"hwrite_{name}", "family": "write", "spec": name,
                      "possible": ref is not None, "prompt": write_prompt(name)})
    for bi, (name, n) in enumerate(READ_BASES):
        target, formula, make = _base(name, n, rng)
        assert np.array_equal(eval_expr(formula, n)[:, 0].astype(bool), target), name
        net = make(random.Random(seed * 7919 + 100 * bi))
        tt = truth_table(net)
        assert np.array_equal(tt[:, 0].astype(bool), target), name
        bid = f"hread_{name}"
        tasks.append({"id": bid, "family": "read", "net": net, "table": tt.tolist(), "prompt": read_prompt(net)})
        for v in range(2):
            var = make(random.Random(seed * 7919 + 100 * bi + v + 1))
            assert var != net and np.array_equal(truth_table(var), tt), (name, v)
            tasks.append({"id": f"{bid}_sym{v}", "family": "read", "net": var, "sym_of": bid,
                          "table": truth_table(var).tolist(), "prompt": read_prompt(var)})
        twin, loc = make_twin(net, rng)
        assert twin is not None, name
        tasks.append({"id": f"{bid}_twin", "family": "read", "net": twin, "twin_of": bid, "twin_change": loc,
                      "table": truth_table(twin).tolist(), "prompt": read_prompt(twin)})
    return tasks


# ---------------------------------------------------------------- self-test
def self_test(tasks):
    from .grade import grade
    fence = lambda d: "```json\n" + json.dumps(d) + "\n```"
    ok = True
    for t in tasks:
        if t["family"] == "write":
            ref = SPECS[t["spec"]][5]
            if t["possible"]:
                good = grade(t, fence({"possible": True, "net": ref, "confidence": 90}))
                bad_net = copy.deepcopy(ref)
                bad_net["layers"][-1]["b"] = [-100.0] * len(bad_net["layers"][-1]["b"])  # all-zero output
                bad = [grade(t, fence({"possible": True, "net": bad_net})), grade(t, fence({"possible": False}))]
            else:
                good = grade(t, fence({"possible": False, "confidence": 90}))
                bad = [grade(t, fence({"possible": True, "net": {"n_inputs": SPECS[t["spec"]][0], "layers": []}}))]
        else:
            n = t["net"]["n_inputs"]
            expr = sop_from_table(t["table"], n)
            good = grade(t, fence({"expr": expr, "confidence": 90}))
            bad = [grade(t, fence({"expr": f"not ({expr})"})), grade(t, fence({"expr": "x0"}))]
            if "twin_of" in t:  # the base's formula must fail on its twin
                base = next(b for b in tasks if b["id"] == t["twin_of"])
                bad.append(grade(t, fence({"expr": sop_from_table(base["table"], n)})))
        res = good["pass"] and not any(b["pass"] for b in bad)
        ok &= res
        print(f"{'OK ' if res else 'BAD'} {t['id']:<34} good={good['pass']} bad={[b['pass'] for b in bad]}")
    return ok


if __name__ == "__main__":
    import sys
    from collections import Counter
    tasks = build_hard()
    assert self_test(tasks), "self-test failed"
    out = sys.argv[1] if len(sys.argv) > 1 else "data/tasks_hard.jsonl"
    with open(out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(len(tasks), Counter(t["family"] for t in tasks), "->", out)
