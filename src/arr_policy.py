"""Small binary boosted tree ensembles with independent logit calibration."""

import numpy as np
from scipy.special import expit
from src.arr import FIELDS


def margin(x, model):
    if x.ndim != 2 or x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid recovered beat evidence")
    score = np.full(len(x), float(model["bias"]))
    for tree in model["trees"]:
        f, lower, upper, threshold, value = map(np.asarray, tree)
        idx = np.zeros(len(x), int)
        for _ in range(len(f)):
            branch = f[idx] >= 0
            if not branch.any():
                break
            nodes = idx[branch]
            left = x[branch, f[nodes]] <= threshold[nodes]
            idx[branch] = np.where(left, lower[nodes], upper[nodes])
        else:
            raise ValueError("Cyclic tree")
        score += value[idx]
    return score


def confidence(x, model):
    return expit(margin(x, model) * model["slope"] + model["offset"])


def classify(labels, idx, x, cfg):
    """Resolve X only. S and N are independent one-vs-rest estimates."""
    if list(FIELDS) != list(cfg["fields"]):
        raise ValueError("Feature mismatch")
    if (
        len(idx) != len(x)
        or (np.diff(idx) <= 0).any()
        or (idx < 0).any()
        or (idx >= len(labels)).any()
        or (labels[idx] != 4).any()
    ):
        raise ValueError("Only unresolved additions can be classified")
    s, n = confidence(x, cfg["s"]), confidence(x, cfg["n"])
    z = dict(zip(FIELDS, x.T, strict=True))
    pre, post, total = z["pre"], z["post"], z["sum"]
    reliable = (z["template_support"] >= 12) & (z["local_similarity"] > 0.95) & (z["scatter"] < 0.08)
    early = (
        reliable
        & (z["call_v"] == 0)
        & (pre < 0.85)
        & (post > 0.8)
        & (total > 1.3)
        & (np.abs(total - 2) > 0.05)
    )
    high = (s >= 0.8) & (n < 0.1)
    agreement = (s >= 0.65) & (n < 0.25) & (pre < 0.70) & (z["call_s"] == 1) & (total < 1.95)
    accepted = early & (high | agreement)
    normal = (
        reliable
        & (n >= 0.997)
        & (z["call_n"] == 1)
        & (z["local_similarity"] > 0.98)
        & (z["scatter"] < 0.06)
        & (np.abs(pre - 1) < 0.09)
        & (np.abs(post - 1) < 0.1)
    )
    out = {}
    for name, positive in (
        ("confidence_only", s >= 0.8),
        ("strict", early & high),
        ("s_only", accepted),
        ("full", accepted),
    ):
        pred = labels.copy()
        if name != "s_only":
            pred[idx[normal & ~positive]] = 0
        pred[idx[positive]] = 1
        out[name] = pred
    return out, s, n
