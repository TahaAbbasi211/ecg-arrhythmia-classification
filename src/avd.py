"""Two ventricular classifiers with conservative margins on a frozen beat grid."""

import numpy as np
from src.avd_features import FIELDS


def logits(x, model):
    """Evaluate the exported numeric splits of histogram gradient boosted trees."""
    if x.ndim != 2 or x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid feature grid")
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), float(model["bias"]))
    for tree in model["trees"]:
        nodes = np.asarray(tree, float)
        if nodes.ndim != 2 or nodes.shape[1] != 5 or not np.isfinite(nodes).all():
            raise ValueError("Invalid tree")
        idx = np.zeros(len(x), int)
        rows = np.arange(len(x))
        for _ in range(len(nodes)):
            leaf = nodes[idx, 2] == 0
            if leaf.all():
                break
            active = rows[~leaf]
            node = nodes[idx[active]]
            left = x[active, node[:, 0].astype(int)] <= node[:, 1]
            idx[active] = np.where(left, node[:, 2], node[:, 3]).astype(int)
        else:
            raise ValueError("Nonterminating tree")
        out += nodes[idx, 4]
    if not np.isfinite(out).all():
        raise ValueError("Invalid model")
    return out


def predict(x, models):
    scores = np.empty(len(x))
    for name, ix in (("retain", x[:, -1] == 2), ("recover", x[:, -1] != 2)):
        if ix.any():
            scores[ix] = logits(x[ix], models[name])
    return scores
