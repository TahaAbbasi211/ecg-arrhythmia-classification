"""Offline verification of residual S calls against recurring ventricular shapes."""

import numpy as np

ROUTES = ("tall", "wide")
FIELDS = (
    "l r amplitude local_amp height normal_fit width match support v_match v_support tall wide".split()
)


def evidence(d):
    gap = abs(d["l"] + d["r"] - 2)
    amp = np.minimum(np.minimum(d["amplitude"], d["local_amp"]), d["height"])
    timing = (
        d["safe"]
        & (d["anchors"] >= 30)
        & (d["l"] > 0.35)
        & (d["l"] < 0.88)
        & (d["r"] > 1.07)
        & (d["r"] < 1.55)
        & (gap < 0.21)
        & (d["band1"] > 3)
        & (d["jitter"] < 0.065)
    )
    stable = timing & (d["scatter"] < 0.14) & (d["v_match"] > 0.93) & (d["v_support"] >= 2)
    tall = (
        stable
        & (d["jitter"] < 0.02)
        & (d["normal_fit"] > 0.90)
        & (amp > 1.22)
        & (d["support"] >= 3)
        & (d["ms"] < 0.5)
        & (d["ratio_z"] > 2)
        & (d["match"] > 0.95)
    )
    wide = (
        stable
        & (d["v_support"] >= 5)
        & (d["width"] > 1.15)
        & (d["amplitude"] < 1.35)
        & (d["v_match"] > 0.97)
    )
    # Cap recurrence so large clusters cannot dominate either morphology score.
    strength = (
        np.minimum(amp, 2)
        + 0.25 * np.log1p(np.minimum(d["support"], 60))
        + 0.025 * np.minimum(d["ratio_z"], 8)
        - gap
    )
    breadth = (
        np.minimum(d["width"], 2.5) / np.maximum(d["height"], 0.6)
        + 0.4 * np.log1p(np.minimum(d["v_support"], 80))
        - 2 * gap
    )
    score = np.column_stack([strength, breadth])
    valid = np.column_stack([tall, wide]) & np.isfinite(score)
    return score, valid, timing & (amp > 1.4)


def policy(grid, data, frozen):
    p, pred = grid
    ix = np.flatnonzero(pred == 1)
    score, valid, amplitude = evidence(data)
    limits = np.asarray(frozen["limits"])
    if score.shape != (len(ix), 2) or limits.shape != (2,) or not np.isfinite(limits).all():
        raise ValueError("Invalid S alignment or thresholds")
    margin = np.where(valid, score - limits, -np.inf)
    route = np.argmax(margin, axis=1)
    top = margin.max(axis=1)
    result = {"previous": grid}
    for name, mask in (("amplitude", amplitude), ("strict", top > 0.1), ("adaptive", top > 0)):
        out = pred.copy()
        out[ix[mask]] = 2
        result[name] = (p, out)
    return result, dict(
        data, tall=score[:, 0], wide=score[:, 1], eligible=valid.any(axis=1), route=route
    )
