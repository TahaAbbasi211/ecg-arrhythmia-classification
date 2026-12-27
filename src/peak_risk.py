"""Experimental secondary veto for lead disagreement near plausible ECG beats."""

import numpy as np
from scipy.special import expit
from src.peak_validation import NAMES, ISOLATION


def possible(x):
    f = dict(zip(NAMES, x.T, strict=True))
    return (
        (np.minimum(f["before"], f["after"]) > ISOLATION)
        & (f["agreement"] == 0)
        & (f["b_quality"] >= 0.35)
        & (f["local_agreement"] >= 0.3)
        & (f["b_relative_slope"] < 0.75)
    )


def predict(x, model):
    """Apply the additive logistic trees with the training library's float32 input precision."""
    x = x.astype(np.float32)
    raw = np.full(len(x), model["bias"], float)
    for tree in model["trees"]:
        left, right, feature, cut, value = map(np.asarray, tree)
        j = np.zeros(len(x), int)
        for _ in range(model["depth"]):
            active = np.flatnonzero(left[j] >= 0)
            if not len(active):
                break
            nodes = j[active]
            j[active] = np.where(x[active, feature[nodes]] <= cut[nodes], left[nodes], right[nodes])
        raw += value[j]
    return expit(raw)


def veto(base, x, model):
    selected = (base == 2) & possible(x)
    selected[selected] = predict(x[selected], model) > model["threshold"]
    return selected
