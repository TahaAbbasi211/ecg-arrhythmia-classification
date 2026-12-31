"""Require a recurring rhythm and stability to any single model omission."""

import numpy as np
from src.ace import policy as initial, confidence, features


def perturb(d, frozen):
    """Drop one ensemble member while keeping all decision thresholds fixed."""
    model = frozen["model"]
    limits = np.asarray(frozen["limits"])
    x = features(d)
    masks = []
    for i in range(len(model["coef"])):
        subset = dict(model, coef=np.delete(model["coef"], i, axis=0))
        low = confidence(x, subset)[0]
        delta = d["evidence"] + (low - d["low"]) - limits[:, None]
        masks.append(np.where(d["masks"], delta, -np.inf).max(axis=0))
    return np.array(masks)


def supported(d):
    """Avoid promoting an isolated burst when incoming intervals rarely recur."""
    if len(d["peaks"]) < 8:
        return False
    return bool(np.median(d["nearby"]) >= 2 and np.median(d["recent"]) >= 0.68)


def policy(a, frozen):
    grids, d = initial(a, frozen)
    p, pred = grids["previous"]
    accept = supported(d)
    margin = d["margin"].copy()
    if d["correct"].any():
        margin = np.minimum(margin, perturb(d, frozen).min(axis=0))
    correct = accept & (margin > 0)
    ix = np.flatnonzero(pred == 1)

    def apply(mask):
        out = pred.copy()
        out[ix[mask]] = 0
        return p, out

    return dict(
        previous=(p, pred),
        unguarded=grids["adaptive"],
        restricted=apply(correct & d["eligible"]),
        conservative=apply(accept & (margin > 0.025)),
        adaptive=apply(correct),
    ), dict(d, supported=accept, correct=correct, minimum_margin=margin)
