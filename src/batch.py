"""Batch inference for validated three-class v3 JSON."""

import numpy as np


def predict(model, x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != model["feature_count"] or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    raw = np.tile(model["baseline"], (len(x), 1))
    rows = np.arange(len(x))
    for group in model["iterations"]:
        for c, tree in enumerate(group):
            left, right, feature, threshold, value = [
                np.asarray(tree[k]) for k in ("left", "right", "feature", "threshold", "value")
            ]
            i = np.zeros(len(x), dtype=int)
            for _ in range(len(left)):
                split = left[i] >= 0
                if not split.any():
                    break
                next_node = np.where(x[rows, feature[i]] <= threshold[i], left[i], right[i])
                i = np.where(split, next_node, i)
            else:
                raise ValueError("Cyclic tree")
            raw[:, c] += value[i]
    p = np.exp(raw - raw.max(1, keepdims=True))
    return np.pad(p / p.sum(1, keepdims=True), ((0, 0), (0, 1)))
