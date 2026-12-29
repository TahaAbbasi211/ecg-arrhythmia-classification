"""Reproduce the two class-specific binary logit transforms without sklearn."""

import numpy as np
from scipy.special import expit
from src.mvr import FIELDS


def margin(x, model):
    if x.ndim != 2 or x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid morphology matrix")
    score = np.full(len(x), float(model["bias"]))
    for tree in model["trees"]:
        col, lo, hi, thr, val = map(np.asarray, tree)
        idx = np.zeros(len(x), int)
        for _ in range(len(col)):
            branch = col[idx] >= 0
            if not branch.any():
                break
            nodes = idx[branch]
            idx[branch] = np.where(x[branch, col[nodes]] <= thr[nodes], lo[nodes], hi[nodes])
        else:
            raise ValueError("Cyclic decision tree")
        score += val[idx]
    return score


def scores(x, cfg):
    if list(FIELDS) != list(cfg["fields"]):
        raise ValueError("Incompatible morphology model")
    out = {}
    for c in ("S", "V"):
        model = cfg[c]
        z = margin(x, model)
        out[c] = expit(model["slope"] * z + model["offset"])
        out["raw_" + c] = expit(z)
    return out
