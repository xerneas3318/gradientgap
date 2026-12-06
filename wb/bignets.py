"""Bigger real networks (issue #25): a digits classifier and grid Pong policies, each with a hand-built twin.

Pong   : state = ball row b, paddle row p (0..7), optionally ball velocity dy in {-1,0,1}.
         Expert = move toward the ball (or where it will be next step: b+dy). Actions up/stay/down.
         trained : 2-16-3 (or 3-16-3) ReLU MLP fit to the expert by gradient descent.
         hand    : same widths; 8 units relu(d-k) and 8 units relu(-d-k) with d = b(+dy)-p, then
                   rescaled per unit and permuted. Graded on EVERY state.
Digits : sklearn load_digits (8x8, pixels 0..16, input x = pixel/16).
         trained : 64-16-10 ReLU MLP, gradient descent.
         hand    : 64-16-10 template net. 10 units = centered class-mean templates, 6 never-firing
                   dense padding units, rescaled and permuted. Questions with one checkable answer,
                   recomputed by running the net in the grader.
usage: python3 -m wb.bignets  -> data/tasks_bignets.jsonl
"""
import json
import sys

import numpy as np

from .net import forward

ACTIONS = ["D", "S", "U"]  # output index 0 = down, 1 = stay, 2 = up
FORMAT = """Network format (JSON):
{"n_inputs": N, "layers": [{"W": [[...], ...], "b": [...], "act": "relu"|"linear"}, ...]}
Each layer computes h = act(W @ h + b), where W has shape (out_dim, in_dim). relu(z) = max(z, 0)."""


def r3(net):
    for L in net["layers"]:
        L["W"] = np.round(np.asarray(L["W"], float), 3).tolist()
        L["b"] = (np.round(np.asarray(L["b"], float), 3) + 0.0).tolist()
    return net


def mk(Ws, bs, n_in):
    return {"n_inputs": n_in, "layers": [{"W": np.asarray(W).tolist(), "b": np.asarray(b).tolist(),
                                          "act": "relu" if i < len(Ws) - 1 else "linear"} for i, (W, b) in enumerate(zip(Ws, bs))]}


def train_mlp(X, y, hidden, n_out, seed, steps=6000, lr=0.01, wd=0.0):
    """Full-batch Adam on softmax cross-entropy. Returns [W1,b1,W2,b2]."""
    rng = np.random.default_rng(seed)
    n = X.shape[1]
    P = [rng.normal(0, np.sqrt(2 / n), (hidden, n)), np.zeros(hidden),
         rng.normal(0, np.sqrt(1 / hidden), (n_out, hidden)), np.zeros(n_out)]
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    Y = np.eye(n_out)[y]
    for t in range(1, steps + 1):
        W1, b1, W2, b2 = P
        z = X @ W1.T + b1; h = np.maximum(z, 0); o = h @ W2.T + b2
        o -= o.max(1, keepdims=True); pr = np.exp(o); pr /= pr.sum(1, keepdims=True)
        g = (pr - Y) / len(X)
        gW2 = g.T @ h + wd * W2; gb2 = g.sum(0)
        gh = g @ W2 * (z > 0)
        gW1 = gh.T @ X + wd * W1; gb1 = gh.sum(0)
        for i, gr in enumerate([gW1, gb1, gW2, gb2]):
            m[i] = 0.9 * m[i] + 0.1 * gr; v[i] = 0.999 * v[i] + 0.001 * gr ** 2
            P[i] = P[i] - lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return P


def disguise(Ws, bs, rng):
    """Per-unit positive rescale + permutation of the hidden layer (exact for ReLU)."""
    W1, b1, W2, b2 = [np.array(a, float) for a in (Ws[0], bs[0], Ws[1], bs[1])]
    c = rng.uniform(0.5, 2.0, W1.shape[0])
    W1 *= c[:, None]; b1 *= c; W2 /= c[None, :]
    perm = rng.permutation(W1.shape[0])
    return [W1[perm], W2[:, perm]], [b1[perm], b2]


# ---------------------------------------------------------------- Pong

def pong_states(dy):
    return np.array([(b, p, d) if dy else (b, p) for b in range(8) for p in range(8) for d in ((-1, 0, 1) if dy else (0,))], float)


# Prior-breaking rules (the story alone does not give these away):
#   toward : d = b (+dy) - p, move by sign(d)
#   mirror : d = (7 - b) - p, the paddle heads to the row mirrored from the ball
#   lazy   : d = b - p, but stay unless |d| >= 2
RULES = {"toward": (1.0, 0.0, 1), "mirror": (-1.0, 7.0, 1), "lazy": (1.0, 0.0, 2)}


def pong_expert(S, dy, rule="toward"):
    sb, off, dead = RULES[rule]
    d = sb * S[:, 0] + off + (S[:, 2] if dy else 0) - S[:, 1]
    return np.where(d >= dead, 2, np.where(d <= -dead, 0, 1))


def pong_hand(dy, rng, rule="toward"):
    n = 3 if dy else 2
    sb, off, dead = RULES[rule]
    a = np.array([sb, -1.0] + ([1.0] if dy else []))
    W1 = np.array([a] * 8 + [-a] * 8); b1 = np.array([off - k for k in range(8)] + [-off - k for k in range(8)], float)
    # up = sum of the 'ball above' ramp units - c; down likewise; stay = 0.
    # c = 0.5 fires at d >= 1; c = 1.5 fires at d >= 2 (unit k=0 has weight 1, the rest >= 0.6)
    W2 = np.zeros((3, 16)); W2[2, :8] = rng.uniform(0.6, 1.4, 8); W2[0, 8:] = rng.uniform(0.6, 1.4, 8)
    W2[2, 0] = W2[0, 8] = 1.0
    c = 0.5 if dead == 1 else 1.5
    b2 = np.array([-c, 0.0, -c])
    Ws, bs = disguise([W1, W2], [b1, b2], rng)
    return r3(mk(Ws, bs, n))


def policy_of(net, dy):
    S = pong_states(dy)
    o = forward(net, S)
    srt = np.sort(o, 1)
    return o.argmax(1), float((srt[:, -1] - srt[:, -2]).min())


def pong_trained(dy, seed, rule="toward"):
    S = pong_states(dy); y = pong_expert(S, dy, rule)
    for s in range(seed, seed + 50):
        P = train_mlp(S / 7.0, y, 16, 3, s, steps=8000, lr=0.01)
        W1 = P[0] / 7.0  # fold input scaling so the net reads raw rows 0..7
        net = r3(mk([W1, P[2]], [P[1], P[3]], S.shape[1]))
        pol, marg = policy_of(net, dy)
        if (pol == y).all() and marg > 0.05:
            return net
    raise RuntimeError("pong training failed")


def pong_prompt(net, dy):
    vin = "[b, p, dy]" if dy else "[b, p]"
    extra = ("\n- dy = the ball's vertical velocity, one of -1, 0, 1." if dy else "")
    grids = ('{"dy=-1": [8 strings], "dy=0": [8 strings], "dy=1": [8 strings]}' if dy else "[8 strings]")
    return f"""Below are the exact weights of a small neural network that is a policy for a grid version of Pong. Work out what it does in every state.

{FORMAT}

Input vector {vin}:
- b = the ball's row, an integer 0..7 (0 = bottom, 7 = top).
- p = the paddle's row, an integer 0..7.{extra}
The network outputs 3 numbers [down, stay, up]; the action taken is the argmax.

Network:
```json
{json.dumps(net)}
```

Give the action for EVERY state. Answer as {'one grid per dy value; each grid is' if dy else 'a grid of'} 8 strings, one per ball row b = 0..7 in order; string b has 8 characters, character p (p = 0..7) is the action at paddle row p: "U" (up), "S" (stay), or "D" (down). End your reply with a JSON code block:
```json
{{"policy": {grids}, "confidence": <0-100, how sure you are every state is right>}}
```"""


def pong_true_policy(net, dy):
    pol, _ = policy_of(net, dy)
    S = pong_states(dy).astype(int)
    if not dy:
        return ["".join(ACTIONS[pol[b * 8 + p]] for p in range(8)) for b in range(8)]
    out = {}
    for d in (-1, 0, 1):
        out[f"dy={d}"] = ["".join(ACTIONS[pol[i]] for i in range(len(S)) if S[i, 0] == b and S[i, 2] == d) for b in range(8)]
    return out


# ---------------------------------------------------------------- Digits

def digits_data():
    from sklearn.datasets import load_digits
    d = load_digits()
    return d.data.astype(float), d.target


def digits_trained(seed, hidden=16):
    X, y = digits_data()
    P = train_mlp(X / 16.0, y, hidden, 10, seed, steps=1500, lr=0.01, wd=1e-4)
    return r3(mk([P[0], P[2]], [P[1], P[3]], 64))  # input is pixel/16


def digits_hand(rng):
    X, y = digits_data(); X = X / 16.0
    mu = X.mean(0)
    T = np.array([X[y == c].mean(0) - mu for c in range(10)])
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    b = np.full(10, 2.0)  # offset so units stay positive (relu ~ identity) and argmax = best template
    padW = rng.normal(0, 0.3, (6, 64)); padb = -np.clip(padW, 0, None).sum(1) - rng.uniform(0.05, 0.5, 6)
    W1 = np.vstack([T, padW]); b1 = np.concatenate([b, padb])
    W2 = np.zeros((10, 16)); W2[:, :10] = np.eye(10); W2[:, 10:] = rng.normal(0, 0.5, (10, 6))
    b2 = np.zeros(10)
    Ws, bs = disguise([W1, W2], [b1, b2], rng)
    return r3(mk(Ws, bs, 64))


def hidden_acts(net, x):
    L = net["layers"][0]
    return np.maximum(np.asarray(L["W"]) @ x + np.asarray(L["b"]), 0)


def logits(net, x, zero_unit=None):
    h = hidden_acts(net, x)
    if zero_unit is not None:
        h = h.copy(); h[zero_unit] = 0
    L = net["layers"][1]
    return np.asarray(L["W"]) @ h + np.asarray(L["b"])


def answer_digits(task):
    """Recompute the one correct answer by running the net."""
    net, q = task["net"], task["q"]
    if q == "unit_class":
        return int(np.argmax(np.asarray(net["layers"][1]["W"])[:, task["unit"]]))
    x = np.asarray(task["image"], float).ravel() / 16.0
    if q == "predict":
        return int(np.argmax(logits(net, x)))
    c = task["cls"]; base = logits(net, x)[c]
    if q == "pixel":
        drops = []
        for r, col in task["pixels"]:
            x2 = x.copy(); x2[r * 8 + col] = 0
            drops.append(base - logits(net, x2)[c])
        return [int(v) for v in task["pixels"][int(np.argmax(drops))]], sorted(drops)
    if q == "hidden":
        drops = [base - logits(net, x, j)[c] for j in range(len(net["layers"][0]["W"]))]
        return int(np.argmax(drops)), sorted(drops)


def img_text(img):
    return "\n".join(" ".join(f"{int(v):2d}" for v in row) for row in img)


def digits_prompt(task):
    net, q = task["net"], task["q"]
    head = f"""Below are the exact weights of a neural network trained (or built) to classify 8x8 handwritten digit images into classes 0..9.

{FORMAT}

Input: the 64 pixels of the image in row-major order (index = 8*row + col), each pixel value v in 0..16 is fed in as x = v/16.
Output: 10 logits, one per class 0..9. Hidden layer: 16 ReLU units, numbered 0..15 in the order of the rows of the first W.

Network:
```json
{json.dumps(net)}
```
"""
    img = ("\nImage (8 rows of 8 pixel values, 0 = blank, 16 = full ink):\n```\n" + img_text(task["image"]) + "\n```\n") if "image" in task else ""
    if q == "predict":
        ask = "Which class does the network predict for this image (argmax of the logits)?"
        fmt = '{"answer": <class 0..9>, "confidence": <0-100>}'
    elif q == "unit_class":
        ask = f"Hidden unit {task['unit']}: per unit of its activation, which class's logit does it increase the most?"
        fmt = '{"answer": <class 0..9>, "confidence": <0-100>}'
    elif q == "pixel":
        ps = ", ".join(f"[{r}, {c}]" for r, c in task["pixels"])
        ask = (f"Consider the logit of class {task['cls']} on this image. Candidate pixels, given as [row, col]: {ps}. "
               f"If exactly one of these pixels is set to 0 (everything else unchanged), which one lowers the class {task['cls']} logit the most?")
        fmt = '{"answer": [row, col], "confidence": <0-100>}'
    else:
        ask = (f"Consider the logit of class {task['cls']} on this image. If exactly one hidden unit's output is forced to 0 "
               f"(after its ReLU), which hidden unit's removal lowers the class {task['cls']} logit the most?")
        fmt = '{"answer": <unit 0..15>, "confidence": <0-100>}'
    return head + img + "\n" + ask + "\n\nYou cannot run code. End your reply with a JSON code block:\n```json\n" + fmt + "\n```"


def digit_tasks(name, style, net, rng, X, y):
    tasks = []
    def add(t):
        t.update(id=f"{name}_{t['qid']}", family="bignet", kind="digits", style=style, net=net)
        t["prompt"] = digits_prompt(t)
        tasks.append(t)
    W2 = np.asarray(net["layers"][1]["W"]); W1 = np.asarray(net["layers"][0]["W"]); b1 = np.asarray(net["layers"][0]["b"])
    # predictions: pick confident images, different true classes
    order = rng.permutation(len(X)); used = set(); n_pred = 0
    for i in order:
        if n_pred == 2: break
        x = X[i] / 16; lg = np.sort(logits(net, x))
        if y[i] in used or lg[-1] - lg[-2] < 0.5: continue
        used.add(y[i]); n_pred += 1
        add({"qid": f"predict{n_pred}", "q": "predict", "image": X[i].reshape(8, 8).astype(int).tolist()})
    # unit -> class (live unit with a clear max)
    live = [j for j in range(16) if np.any(X / 16 @ W1[j] + b1[j] > 0)]
    for j in rng.permutation(live):
        s = np.sort(W2[:, j])
        if s[-1] - s[-2] > 0.2:
            add({"qid": "unitclass", "q": "unit_class", "unit": int(j)}); break
    # pixel and hidden ablations on the predicted class of fresh images
    k_pix = k_hid = 0
    for i in order[50:]:
        if k_pix == 2 and k_hid == 2: break
        x = X[i] / 16; c = int(np.argmax(logits(net, x))); img = X[i].reshape(8, 8).astype(int).tolist()
        if k_pix < 2:
            on = np.flatnonzero(X[i] >= 6)
            if len(on) >= 6:
                pix = [[int(p // 8), int(p % 8)] for p in rng.choice(on, 6, replace=False)]
                t = {"q": "pixel", "image": img, "cls": c, "pixels": pix, "net": net}
                _, d = answer_digits(t)
                if d[-1] - d[-2] > 0.15 * max(abs(d[-1]), 1e-9) and d[-1] > 0.1:
                    k_pix += 1; t.pop("net"); t["qid"] = f"pixel{k_pix}"; add(t); continue
        if k_hid < 2:
            t = {"q": "hidden", "image": img, "cls": c, "net": net}
            _, d = answer_digits(t)
            if d[-1] - d[-2] > 0.15 * max(abs(d[-1]), 1e-9) and d[-1] > 0.2:
                k_hid += 1; t.pop("net"); t["qid"] = f"hidden{k_hid}"; add(t)
    return tasks


# ---------------------------------------------------------------- grading

def grade_bignet(task, ans):
    r = {}
    if task["kind"] == "pong":
        truth = pong_true_policy(task["net"], task["dy"])
        got = ans["policy"]
        if task["dy"]:
            pairs = [(truth[k], got.get(k, [])) for k in truth]
        else:
            pairs = [(truth, got)]
        tot = ok = 0
        for tg, gg in pairs:
            for b in range(8):
                row = str(gg[b]).strip().upper() if b < len(gg) else ""
                for p in range(8):
                    tot += 1; ok += int(p < len(row) and row[p] == tg[b][p])
        r["acc"] = ok / tot
        r["pass"] = ok == tot
    else:
        a = answer_digits(task)
        truth = a[0] if isinstance(a, tuple) else a
        got = ans["answer"]
        r["pass"] = (list(map(int, got)) == truth) if isinstance(truth, list) else int(got) == truth
    return r


def reference_answers(task):
    """(correct, wrong) answer dicts for selftest."""
    if task["kind"] == "pong":
        good = pong_true_policy(task["net"], task["dy"])
        flip = lambda g: [s[::-1] for s in g[::-1]]
        bad = {k: flip(v) for k, v in good.items()} if task["dy"] else flip(good)
        if bad == good:
            bad = {k: ["S" * 8] * 8 for k in good} if task["dy"] else ["S" * 8] * 8
        return {"policy": good}, {"policy": bad}
    a = answer_digits(task)
    truth = a[0] if isinstance(a, tuple) else a
    if task["q"] == "pixel":
        wrong = next(p for p in task["pixels"] if p != truth)
    elif task["q"] == "hidden":
        wrong = (truth + 1) % 16
    else:
        wrong = (truth + 1) % 10
    return {"answer": truth}, {"answer": wrong}


def main(out="data/tasks_bignets.jsonl"):
    np.seterr(all="ignore")  # spurious matmul warnings from macOS Accelerate
    rng = np.random.default_rng(25)
    tasks = []
    for dy in (False, True):
        for style, net in (("hand", pong_hand(dy, rng)), ("trained", pong_trained(dy, 7))):
            name = f"pong{'_dy' if dy else ''}_{style}"
            t = {"id": name, "family": "bignet", "kind": "pong", "style": style, "dy": dy, "rule": "toward", "net": net}
            t["prompt"] = pong_prompt(net, dy)
            _, marg = policy_of(net, dy)
            print(name, "params", sum(np.size(L["W"]) + np.size(L["b"]) for L in net["layers"]), "min margin", round(marg, 3))
            tasks.append(t)
    X, y = digits_data()
    for style, net in (("hand", digits_hand(rng)), ("trained", digits_trained(3))):
        acc = (np.argmax(forward(net, X / 16), 1) == y).mean()
        print(f"digits_{style} acc {acc:.3f} params {sum(np.size(L['W']) + np.size(L['b']) for L in net['layers'])}")
        tasks += digit_tasks(f"digits_{style}", style, net, np.random.default_rng(1), X, y)
    rng2 = np.random.default_rng(250)  # separate stream so the nets above stay unchanged
    for rule in ("mirror", "lazy"):
        for style, net in (("hand", pong_hand(False, rng2, rule)), ("trained", pong_trained(False, 7, rule))):
            S = pong_states(False)
            assert (policy_of(net, False)[0] == pong_expert(S, False, rule)).all()
            t = {"id": f"pong_{rule}_{style}", "family": "bignet", "kind": "pong", "style": style, "dy": False, "rule": rule, "net": net}
            t["prompt"] = pong_prompt(net, False)
            print(t["id"], "min margin", round(policy_of(net, False)[1], 3))
            tasks.append(t)
    with open(out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    for t in tasks:
        g, _ = reference_answers(t)
        print(t["id"], len(t["prompt"]), "chars", g if t["kind"] != "pong" else "")
    print(len(tasks), "tasks ->", out)


def report(runs="runs/bignets", tasks="data/tasks_bignets.jsonl", out="results/bignets_summary.md"):
    """Pass rates per model, split by kind and hand vs trained (latest result per model/task)."""
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(tasks)}
    res = {}
    for l in open(f"{runs}/results.jsonl"):
        r = json.loads(l)
        if r["id"] in meta:
            res[(r["model"], r["id"])] = r
    models = [m for m in ("haiku", "sonnet", "opus", "claude-fable-5-2") if any(k[0] == m for k in res)]
    groups = [(f"{k} {s}", [i for i, t in meta.items() if t["kind"] == k.split("-")[0] and t["style"] == s and t.get("rule", "toward") in rules])
              for k, rules in (("pong", ("toward",)), ("pong-prior-breaking", ("mirror", "lazy")), ("digits", ("toward",))) for s in ("hand", "trained")]
    lines = ["# Big nets (issue #25)", "", "No tools, single sample, exact graders (wb/bignets.py). Pong cells: tasks passed (mean state accuracy).", "",
             "| Group | n | " + " | ".join(models) + " |", "|" + "---|" * (len(models) + 2)]
    for g, ids in groups:
        cells = []
        for m in models:
            rs = [res[(m, i)] for i in ids if (m, i) in res]
            c = f"{sum(r['pass'] for r in rs)}/{len(rs)}"
            if g.startswith("pong") and rs:
                c += f" ({np.mean([r.get('acc') or 0 for r in rs]):.0%})"
            cells.append(c)
        lines.append(f"| {g} | {len(ids)} | " + " | ".join(cells) + " |")
    lines += ["", "## Per task", "", "| Task | " + " | ".join(models) + " |", "|" + "---|" * (len(models) + 1)]
    for i in meta:
        lines.append(f"| {i} | " + " | ".join(("PASS" if res[(m, i)]["pass"] else "fail") + (f" {res[(m, i)]['acc']:.2f}" if res[(m, i)].get("acc") is not None else "")
                                              if (m, i) in res else "-" for m in models) + " |")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
