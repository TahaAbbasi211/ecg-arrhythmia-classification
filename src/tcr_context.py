"""Offline RR sequences with the center decision masked and local timing votes."""

import numpy as np
from scipy.ndimage import median_filter
from src.encoder_rank import revise
from src.mve_consensus import evaluate

DIM = 36


def sequence(p, keep, prior):
    if (
        p.ndim != 1
        or keep.dtype != bool
        or keep.shape != p.shape
        or prior.shape != p.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
    ):
        raise ValueError("Invalid timeline")
    ids = np.flatnonzero(keep)
    if len(ids) < 3:
        raise ValueError("Insufficient beat context")
    t = p[ids]
    typical = np.median(np.diff(t))
    rr = np.diff(t, prepend=t[0] - typical, append=t[-1] + typical)
    base = median_filter(rr, size=41, mode="nearest")
    i = np.arange(len(t))
    # Ten adjacent intervals surround the candidate. No predicted center label enters.
    intervals = np.pad(rr, (4, 4), mode="edge")[i[:, None] + np.arange(10)]
    local = np.clip(np.log(intervals / base[i, None]), -1.5, 1.5)
    neighbors = i[:, None] + np.array([-4, -3, -2, -1, 1, 2, 3, 4])
    labels = np.pad(prior[ids], (4, 4), constant_values=5)[neighbors + 4]
    indicators = (labels[:, :, None] == np.arange(3)).reshape(len(t), -1)
    return np.column_stack((local, np.log(base[i] / typical), np.log(base[i] / 360.0), indicators))


def support(t, codes, seq, loc):
    """Past and future votes of beats with similar coupling and return times."""
    result = np.zeros((len(loc), 8))
    for lo in range(0, len(loc), 64):
        anchor = loc[lo : lo + 64]
        gap = (t[None, :] - t[anchor, None]) / 360
        delta = np.abs(seq[anchor, None, 4] - seq[None, :, 4]) + np.abs(
            seq[anchor, None, 5] - seq[None, :, 5]
        )
        weight = np.exp(-delta / 0.10 - np.abs(gap) / 180)
        for k, side in enumerate((gap < 0, gap > 0)):
            w = weight * side
            counts = w @ (codes[:, None] == np.arange(3))
            result[lo : lo + len(anchor), 3 * k : 3 * k + 3] = counts / (
                1 + counts.sum(1, keepdims=True)
            )
        near = (delta < 0.12) & (gap != 0)
        result[lo : lo + len(anchor), 6:] = near @ (codes[:, None] == np.array([1.0, 2.0])).astype(float)
    return result


def residual(a, person, model):
    policies, s = evaluate(a, person, model)
    prior = policies["full"]
    take = s["route"] == 0
    idx = a["idx"][take]
    p, keep = a["p"], a["keep"]
    revise(prior, keep, idx, np.zeros(len(idx), bool))
    loc = np.searchsorted(np.flatnonzero(keep), idx)
    seq = sequence(p, keep, prior) if len(idx) else np.empty((0, DIM))
    votes = support(p[keep], prior[keep], seq, loc)
    return dict(
        prior=prior,
        idx=idx,
        x=a["x"][take],
        prob=s["score"][take],
        stacked=s["stacked"][take],
        spread=s["sd"][take],
        seq=seq[loc],
        votes=votes,
    )
