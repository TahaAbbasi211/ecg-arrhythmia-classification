"""Keep classified events fixed and gate additional S/V calls by patient morphology."""

import numpy as np
from src.mvr import FIELDS
from src.mvr_scores import scores
from src.rsn import isolated


def limit(mask, score, n):
    if mask.sum() <= n:
        return mask
    ranks = np.argsort(-score[mask], kind="stable")
    selected = np.zeros_like(mask)
    selected[np.flatnonzero(mask)[ranks[:n]]] = True
    return selected


def gates(x, prob):
    z = dict(zip(FIELDS, x.T, strict=True))
    s, v = prob["S"], prob["V"]
    pre, post, total = z["pre"], z["post"], z["sum"]
    jitter = np.maximum(z["stable_previous"], z["stable_following"])
    anchors = z["anchors"] >= 12
    # Match the weaker slope and longer duration of repeated non-dominant complexes.
    ventricular = (
        anchors
        & (v > 0.68)
        & (z["call_v"] == 1)
        & (z["ventricular_support"] >= 20)
        & (pre < 0.79)
        & (post > 1.17)
        & (np.abs(total - 2) < 0.18)
        & (jitter < 0.10)
        & (z["scatter"] < 0.13)
        & (z["normal_shape"] < 0.88)
        & (z["relative_slope"] < 0.85)
        & (z["relative_width"] > 1.2)
    )
    similar = (
        anchors
        & (s > 0.80)
        & (v < 0.04)
        & (z["call_s"] == 1)
        & (z["local_shape"] > 0.95)
        & (z["normal_shape"] > 0.95)
        & (z["scatter"] < 0.08)
        & (jitter < 0.20)
        & (pre < 0.85)
        & (post > 0.8)
        & (post < 1.6)
    )
    supraventricular = similar & (
        ((s > 0.85) & (pre < 0.78) & (np.abs(total - 2) > 0.07) & (post > 1.10))
        | ((s > 0.90) & (jitter < 0.05))
        | ((s > 0.84) & (jitter < 0.05) & (pre < 0.75) & (post > 1.10))
    )
    return dict(
        score_only=(s > 0.85, v > 0.68),
        morphology=(supraventricular, ventricular),
        balanced=(limit(supraventricular, s, 24), limit(ventricular, v, 96)),
    )


def merge(a, s, v):
    p, base, q, old = [a[k] for k in ("p", "base", "q", "existing")]
    if (
        len(p) != len(base)
        or any(t.shape != q.shape or t.dtype != bool for t in (s, v, old))
        or (np.diff(p) <= 0).any()
        or (np.diff(q) <= 0).any()
        or not isolated(q[~old], p).all()
        or not np.isin(q[old], p[base == 4]).all()
    ):
        raise ValueError("Invalid rescue timeline")
    take = s ^ v
    pred = base.copy()
    additions = np.where(v, 2, 1)
    replace = old & take
    pred[np.searchsorted(p, q[replace])] = additions[replace]
    new = take & ~old
    peaks = np.r_[p, q[new]]
    order = np.argsort(peaks)
    return peaks[order], np.r_[pred, additions[new]][order]


def evaluate(a, cfg):
    if len(a["x"]) != len(a["q"]):
        raise ValueError("Candidate count mismatch")
    prob = scores(a["x"], cfg)
    masks = gates(a["x"], prob)
    return {k: merge(a, *m) for k, m in masks.items()}, prob
