"""Frozen V/F routing for the five-class research classifier. Never changes N, S or X."""

import numpy as np
from scipy.special import expit, logit


def blend(p, vf, alpha):
    p = np.asarray(p, float)
    if vf.shape != (len(p), 5) or p.ndim != 1 or not np.isfinite(vf).all():
        raise ValueError("Invalid pair inputs")
    if (
        not ((p >= 0) & (p <= 1)).all()
        or not ((vf >= 0) & (vf <= 1)).all()
        or not np.allclose(vf.sum(1), 1)
    ):
        raise ValueError("Invalid scores")
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid parent weight")
    odds = np.log(vf[:, 3].clip(1e-12)) - np.log(vf[:, 2].clip(1e-12))
    return expit(logit(p.clip(1e-9, 1 - 1e-9)) + alpha * odds)


def revise(vf, p, rule):
    low, high, alpha = rule
    if not 0 <= low < high <= 1:
        raise ValueError("Overlapping V/F limits")
    score = blend(p, vf, alpha)
    pred = vf.argmax(1)
    out = pred.copy()
    out[(pred == 3) & (score <= low)] = 2
    out[(pred == 2) & (score >= high)] = 3
    return out


def variants(scores):
    return dict(
        cnn=scores["cnn"],
        sequence=scores["sequence"],
        replicate=scores["replicate"],
        hybrid=(scores["sequence"].astype(float) + scores["replicate"]) * 0.5,
    )
