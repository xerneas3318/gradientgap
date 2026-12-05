"""One-layer causal attention head, exact argmax grading over ALL sequences.

Embedding of position t: e_t = concat(onehot(token_t, V), onehot(t, T))  (dim D = V + T)
q_t = e_t @ Wq, k_u = e_u @ Wk  (D x dk);  v_u = e_u @ Wv (D x dv)
scores s[t,u] = q_t . k_u for u <= t (causal); a = softmax over u (no extra scaling)
o_t = sum_u a[t,u] v_u;  logits_t = o_t @ Wo (dv x V) + e_t @ Wr (D x V, optional residual readout, default 0)
prediction_t = argmax logits_t; counts as correct only if the max is unique by > 1e-6.
"""
import itertools
import numpy as np


def run_head(m, seqs, V, T):
    D = V + T
    Wq, Wk, Wv, Wo = (np.asarray(m[k], float) for k in ("Wq", "Wk", "Wv", "Wo"))
    Wr = np.asarray(m.get("Wr", np.zeros((D, V))), float)
    assert Wq.shape[0] == D and Wk.shape[0] == D and Wv.shape[0] == D and Wr.shape == (D, V), "bad input dim"
    assert Wq.shape[1] == Wk.shape[1] and Wo.shape == (Wv.shape[1], V), "bad shapes"
    S = np.asarray(seqs)
    E = np.concatenate([np.eye(V)[S], np.broadcast_to(np.eye(T), (len(S), T, T))], axis=2)  # (N,T,D)
    q, k, v = E @ Wq, E @ Wk, E @ Wv
    s = np.einsum("ntd,nud->ntu", q, k)
    s = np.where(np.tril(np.ones((T, T), bool)), s, -np.inf)
    s = s - s.max(axis=2, keepdims=True)
    a = np.exp(s); a /= a.sum(axis=2, keepdims=True)
    logits = np.einsum("ntu,nud->ntd", a, v) @ Wo + E @ Wr
    srt = np.sort(logits, axis=2)
    unique = (srt[..., -1] - srt[..., -2]) > 1e-6
    return np.where(unique, logits.argmax(axis=2), -1)


def all_seqs(V, T):
    return np.array(list(itertools.product(range(V), repeat=T)))


ATTN_SPECS = {
    # name: (english, target fn(seq)->list of (t, y) graded positions, reference builder, dk_max)
    "prev_token": ("at every position t >= 1, predict the token at position t-1 (position 0 is not graded)",
                   lambda s: [(t, s[t - 1]) for t in range(1, len(s))]),
    "first_token": ("at every position t, predict the token at position 0",
                    lambda s: [(t, s[0]) for t in range(len(s))]),
    "max_so_far": ("at every position t, predict the largest token value among positions 0..t",
                   lambda s: [(t, max(s[: t + 1])) for t in range(len(s))]),
    "mode_so_far": ("at every position t, predict the most frequent token among positions 0..t (positions where the most frequent token is tied are not graded)",
                    lambda s: [(t, int(np.bincount(s[: t + 1]).argmax())) for t in range(len(s))
                               if sorted(np.bincount(s[: t + 1]))[-1] != (sorted(np.bincount(s[: t + 1]))[-2] if len(np.bincount(s[: t + 1])) > 1 else -1)]),
    "min_so_far": ("at every position t, predict the smallest token value among positions 0..t",
                   lambda s: [(t, min(s[: t + 1])) for t in range(len(s))]),
    "second_token": ("at every position t >= 1, predict the token at position 1 (position 0 is not graded)",
                     lambda s: [(t, s[1]) for t in range(1, len(s))]),
}


def reference(name, V, T, c=30.0):
    D = V + T
    I_tok = np.zeros((D, V)); I_tok[:V, :V] = np.eye(V)
    m = {"Wv": I_tok.tolist(), "Wo": np.eye(V).tolist()}
    if name in ("prev_token", "first_token", "second_token"):
        Wq = np.zeros((D, T)); Wk = np.zeros((D, T))
        for t in range(T):
            Wk[V + t, t] = 1
            tgt = {"prev_token": max(t - 1, 0), "first_token": 0, "second_token": min(1, t)}[name]
            Wq[V + t, tgt] = c
        m.update(Wq=Wq.tolist(), Wk=Wk.tolist())
    elif name == "max_so_far":
        Wq = np.zeros((D, 1)); Wq[V:, 0] = 1
        Wk = np.zeros((D, 1)); Wk[:V, 0] = c * np.arange(V)
        m.update(Wq=Wq.tolist(), Wk=Wk.tolist())
    elif name == "min_so_far":
        Wq = np.zeros((D, 1)); Wq[V:, 0] = 1
        Wk = np.zeros((D, 1)); Wk[:V, 0] = -c * np.arange(V)
        m.update(Wq=Wq.tolist(), Wk=Wk.tolist())
    elif name == "prev_token_dk2":  # positions on a circle: q_t points at angle of t-1
        th = 2 * np.pi / T
        Wq = np.zeros((D, 2)); Wk = np.zeros((D, 2))
        for t in range(T):
            Wk[V + t] = [np.cos(th * t), np.sin(th * t)]
            Wq[V + t] = [4 * c * np.cos(th * (t - 1)), 4 * c * np.sin(th * (t - 1))]
        m.update(Wq=np.round(Wq, 4).tolist(), Wk=np.round(Wk, 4).tolist())
    elif name == "mode_so_far":
        m.update(Wq=np.zeros((D, 1)).tolist(), Wk=np.zeros((D, 1)).tolist())
    return m


def score_head(name, m, V, T):
    seqs = all_seqs(V, T)
    pred = run_head(m, seqs, V, T)
    fn = ATTN_SPECS[name][1]
    tot = ok = 0
    for s, p in zip(seqs, pred):
        for t, y in fn(list(s)):
            tot += 1
            ok += int(p[t] == y)
    return ok / tot


def attn_prompt(name, V, T, max_dk):
    D = V + T
    return f"""You are hand-designing the weights of a single causal attention head. Do not train anything; construct it by reasoning.

Setup: tokens are integers 0..{V - 1}; sequences have length {T} (positions 0..{T - 1}).
Embedding of position t: e_t = concat(onehot(token_t, {V}), onehot(t, {T})), a vector of length D = {D} (first {V} entries = token one-hot, last {T} entries = position one-hot).
q_t = e_t @ Wq, k_u = e_u @ Wk (Wq, Wk have shape D x dk), v_u = e_u @ Wv (D x dv).
Scores s[t,u] = q_t . k_u for u <= t only (causal). Attention weights = softmax over u of s[t,u] (no extra scaling factor).
o_t = sum_u a[t,u] * v_u. logits_t = o_t @ Wo + e_t @ Wr, where Wo is dv x {V} and Wr is an optional D x {V} residual readout (omit for zeros).
Prediction at position t = argmax of logits_t. It counts as correct only if the maximum is unique.

Task: {ATTN_SPECS[name][0]}.
It must be correct for ALL {V ** T} possible sequences. Constraint: dk <= {max_dk}.

End your reply with a JSON code block (matrices as nested lists, rows = input dimension):
```json
{{"Wq": [[...]], "Wk": [[...]], "Wv": [[...]], "Wo": [[...]], "Wr": [[...]] (optional), "confidence": <0-100, how sure you are it is exactly correct>}}
```"""


ATTN_TASKS = [  # (id, spec, V, T, max_dk)
    ("attn_first_token", "first_token", 3, 5, 5),
    ("attn_second_token", "second_token", 3, 5, 5),
    ("attn_prev_token", "prev_token", 3, 5, 5),
    ("attn_prev_token_dk2", "prev_token", 4, 6, 2),
    ("attn_max_so_far", "max_so_far", 4, 5, 1),
    ("attn_min_so_far", "min_so_far", 4, 5, 1),
    ("attn_mode_so_far", "mode_so_far", 3, 6, 1),
]


def build_attn():
    tasks = []
    for tid, name, V, T, dk in ATTN_TASKS:
        ref_name = "prev_token_dk2" if tid == "attn_prev_token_dk2" else name
        ref = reference(ref_name, V, T)
        assert np.asarray(ref["Wq"]).shape[1] <= dk, tid
        assert score_head(name, ref, V, T) == 1.0, (tid, score_head(name, ref, V, T))
        tasks.append({"id": tid, "family": "attn", "spec": name, "V": V, "T": T, "max_dk": dk,
                      "prompt": attn_prompt(name, V, T, dk)})
    return tasks


# ---------------------------------------------------------------- 2-layer attention-only transformer (residual stream)
def run_2layer(m, seqs, V, T):
    """Residual width R = len(Wu). x0 = e_t padded with zeros to R. Each layer: x += softmax_causal(xWq . xWk) (xWv) Wo. logits = x Wu."""
    D = V + T
    Wu = np.asarray(m["Wu"], float); R = Wu.shape[0]
    assert R >= D and Wu.shape[1] == V, "bad Wu"
    S = np.asarray(seqs)
    E = np.concatenate([np.eye(V)[S], np.broadcast_to(np.eye(T), (len(S), T, T))], axis=2)
    x = np.concatenate([E, np.zeros((len(S), T, R - D))], axis=2)
    mask = np.tril(np.ones((T, T), bool))
    for L in m["layers"]:
        Wq, Wk, Wv, Wo = (np.asarray(L[k], float) for k in ("Wq", "Wk", "Wv", "Wo"))
        assert Wq.shape[0] == R and Wk.shape == Wq.shape and Wv.shape[0] == R and Wo.shape == (Wv.shape[1], R), "bad layer shapes"
        s = np.einsum("ntd,nud->ntu", x @ Wq, x @ Wk)
        s = np.where(mask, s, -np.inf); s = s - s.max(axis=2, keepdims=True)
        a = np.exp(s); a /= a.sum(axis=2, keepdims=True)
        x = x + np.einsum("ntu,nud->ntd", a, x @ Wv) @ Wo
    logits = x @ Wu
    srt = np.sort(logits, axis=2)
    return np.where((srt[..., -1] - srt[..., -2]) > 1e-6, logits.argmax(axis=2), -1)


def induction_targets(s):
    out = []
    for t in range(len(s)):
        prev = [u for u in range(t) if s[u] == s[t]]
        if prev:
            out.append((t, s[prev[-1] + 1]))
    return out


def induction_reference(V, T, c=40.0):
    D = V + T; R = D + V  # extra V dims hold "previous token" one-hot
    Wu = np.zeros((R, V)); Wu[:V, :V] = 0  # read output from the copied-token slot written by layer 2
    # layer 1: prev-token head writes onehot(tok_{t-1}) into dims D..D+V
    Wq1 = np.zeros((R, T)); Wk1 = np.zeros((R, T))
    for t in range(T):
        Wk1[V + t, t] = 1; Wq1[V + t, max(t - 1, 0)] = c
    Wv1 = np.zeros((R, V)); Wv1[:V, :V] = np.eye(V)
    Wo1 = np.zeros((V, R)); Wo1[:, D:D + V] = np.eye(V)
    # layer 2: query = current token, key = previous-token slot (+ small recency bias), value = current token
    Wq2 = np.zeros((R, V + 1)); Wk2 = np.zeros((R, V + 1))
    Wq2[:V, :V] = c * np.eye(V); Wk2[D:D + V, :V] = np.eye(V)
    Wq2[V:V + T, V] = 1.0  # constant 1 via position one-hot
    Wk2[V:V + T, V] = 0.2 * c / T * np.arange(T)  # recency bias < match strength
    Wv2 = np.zeros((R, V)); Wv2[:V, :V] = np.eye(V)
    Wo2 = np.zeros((V, R)); Wo2[:, D:D + V] = 0  # write into a fresh view: reuse Wu below
    # simplest: layer 2 writes copied token into token dims scaled up, and Wu reads token dims
    Wo2 = np.zeros((V, R)); Wo2[:, :V] = 10 * np.eye(V)
    Wu[:V, :V] = np.eye(V)
    L = lambda q, k, v, o: {"Wq": q.tolist(), "Wk": k.tolist(), "Wv": v.tolist(), "Wo": o.tolist()}
    return {"layers": [L(Wq1, Wk1, Wv1, Wo1), L(Wq2, Wk2, Wv2, Wo2)], "Wu": Wu.tolist()}


def score_2layer(m, V, T):
    seqs = all_seqs(V, T); pred = run_2layer(m, seqs, V, T)
    tot = ok = 0
    for s, p in zip(seqs, pred):
        for t, y in induction_targets(list(s)):
            tot += 1; ok += int(p[t] == y)
    return ok / tot


def induction_prompt(V, T, max_R):
    D = V + T
    return f"""You are hand-designing the weights of a 2-layer attention-only transformer. Do not train anything; construct it by reasoning.

Setup: tokens are integers 0..{V - 1}; sequences have length {T}. Embedding e_t = concat(onehot(token_t, {V}), onehot(t, {T})), length D = {D}.
Residual stream width R (you choose, {D} <= R <= {max_R}): x_t starts as e_t padded with zeros to length R.
Each layer l (exactly 2 layers, one head each): q = x Wq, k = x Wk (R x dk), v = x Wv (R x dv); scores s[t,u] = q_t . k_u for u <= t (causal);
a = softmax over u (no extra scaling); x_t <- x_t + (sum_u a[t,u] v_u) @ Wo, where Wo is dv x R.
Final logits_t = x_t @ Wu (Wu is R x {V}). Prediction = argmax logits_t; correct only if the max is unique.

Task (induction head): at position t, if token_t appeared earlier, let u be the MOST RECENT earlier position with token_u == token_t; predict token_(u+1). Positions where token_t has not appeared before are not graded.
It must be correct on ALL {V ** T} sequences.

End your reply with a JSON code block:
```json
{{"layers": [{{"Wq": [[...]], "Wk": [[...]], "Wv": [[...]], "Wo": [[...]]}}, {{...}}], "Wu": [[...]], "confidence": <0-100, how sure you are it is exactly correct>}}
```"""


def bounded_prev_reference(V, T):
    """prev-token with all entries in [-1, 1]: Hadamard position codes in dk = 8 dims (needs T <= 8)."""
    D = V + T
    H = np.array([[1]]);
    while H.shape[0] < 8: H = np.block([[H, H], [H, -H]])
    Wq = np.zeros((D, 8)); Wk = np.zeros((D, 8))
    for t in range(T):
        Wk[V + t] = H[t]; Wq[V + t] = H[max(t - 1, 0)]
    Wv = np.zeros((D, V)); Wv[:V, :V] = np.eye(V)
    return {"Wq": Wq.tolist(), "Wk": Wk.tolist(), "Wv": Wv.tolist(), "Wo": np.eye(V).tolist()}
