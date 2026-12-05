"""Tiny network format + exact evaluation.

A network is a dict: {"n_inputs": int, "layers": [{"W": [[...]], "b": [...], "act": "relu"|"step"|"linear"}, ...]}
Forward: h = act(W @ h + b), W has shape (out, in). Inputs are 0/1 vectors.
Boolean output of a single-output net: final value > 0.5.
"""
import itertools
import numpy as np

ACTS = {
    "relu": lambda z: np.maximum(z, 0.0),
    "step": lambda z: (z > 0).astype(float),  # step(0) = 0
    "linear": lambda z: z,
}


def forward(net, X):
    h = np.asarray(X, dtype=float)
    for L in net["layers"]:
        W = np.asarray(L["W"], dtype=float)
        b = np.asarray(L["b"], dtype=float)
        if W.ndim != 2 or W.shape[1] != h.shape[1] or b.shape != (W.shape[0],):
            raise ValueError(f"shape mismatch: W{W.shape} b{b.shape} input width {h.shape[1]}")
        if L.get("act") not in ACTS:
            raise ValueError(f"unknown act {L.get('act')}")
        h = ACTS[L["act"]](h @ W.T + b)
    return h


def all_inputs(n):
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)


def truth_table(net):
    """Boolean outputs (rows = all inputs, cols = outputs)."""
    X = all_inputs(net["n_inputs"])
    return (forward(net, X) > 0.5).astype(int)


def validate(net, constraints):
    """Return list of constraint violations (empty = ok)."""
    errs = []
    layers = net.get("layers", [])
    if "n_layers" in constraints and len(layers) != constraints["n_layers"]:
        errs.append(f"expected {constraints['n_layers']} layers, got {len(layers)}")
    if "max_hidden" in constraints:
        for L in layers[:-1]:
            if len(L["W"]) > constraints["max_hidden"]:
                errs.append(f"hidden width {len(L['W'])} > {constraints['max_hidden']}")
    if "acts" in constraints:
        for L in layers:
            if L.get("act") not in constraints["acts"]:
                errs.append(f"activation {L.get('act')} not allowed")
    if "weight_set" in constraints:  # applies to W entries only (biases free)
        allowed = set(constraints["weight_set"])
        for L in layers:
            for v in np.ravel(L["W"]).tolist():
                if float(v) not in allowed:
                    errs.append(f"value {v} not in {sorted(allowed)}")
                    break
    return errs
