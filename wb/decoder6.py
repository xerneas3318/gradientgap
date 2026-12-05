"""The critique's 6-line decoder: read clauses straight off layer 0 of a unit-per-clause net."""
import numpy as np
from .net import all_inputs


def decode6(net):
    L = net["layers"][0]; W = np.array(L["W"], float); b = np.array(L["b"], float)
    clauses = [[(j, w > 0) for j, w in enumerate(row) if abs(w) > 0.5 * np.abs(row).max()]
               for row, bb in zip(W, b) if bb >= -20 and np.abs(row).max() > 0]
    X = all_inputs(net["n_inputs"]).astype(int)
    return np.array([[int(any(all((x[v] == 1) == p for v, p in c) for c in clauses))] for x in X]), clauses
