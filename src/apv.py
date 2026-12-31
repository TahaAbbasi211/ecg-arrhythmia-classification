"""Bounded local/global fusion for verifying residual S calls."""

import numpy as np
from src.apv_features import EXTRA

ROUTES = ("pause", "faint", "opposite")
FIELDS = EXTRA + "valid margin reliability local_fit score limit".split()


def evidence(d):
    # The old descriptor can be absent at the start of a recording.
    margin = np.where(d["valid"], np.clip(d["margin"], -0.5, 0.5), 0.0)
    reliability = np.minimum(1, d["supports"] / 20) * d["agreement"]
    quality = (d["usable"] > 0) & (d["supports"] >= 8) & (d["snr"] > 20) & (d["noise"] < 5)
    fit = 0.4 * d["shape_v"] + 0.35 * d["slope_v"] + 0.25 * d["tail_v"]
    gap = d["tail_v"] - d["tail_n"]
    pause = (
        quality
        & d["valid"]
        & (d["call"] == 2)
        & (d["amplitude"] > 1.5)
        & (d["flanked"] == 2)
        & (d["agreement"] > 0.15)
        & (d["shape_v"] > 0.95)
        & (d["tail_v"] > 0.95)
        & (d["slope_v"] > 0.70)
        & (gap > 0.2)
    )
    faint = (
        quality
        & (d["shape_n"] > 0)
        & (~d["valid"] | (d["call"] == 1))
        & (d["amplitude"] > 0.35)
        & (d["amplitude"] < 0.85)
        & (d["flanked"] == 2)
        & (d["cycle"] > 1.75)
        & (d["cycle"] < 2.25)
        & (d["pause"] > 0.9 * d["delay_min"])
        & (d["similar_n"] == 0)
        & (d["shape_v"] > 0.90)
        & (d["slope_v"] > 0.90)
        & (d["tail_v"] > 0.85)
        & (d["shape_v"] > d["shape_n"] + 0.04)
    )
    opposite = (
        quality
        & d["valid"]
        & (d["call"] == 1)
        & (d["amplitude"] > 0.35)
        & (d["amplitude"] < 1.1)
        & (d["flanked"] >= 1)
        & (d["shape_n"] < 0)
        & (d["tail_n"] < 0)
        & (d["shape_v"] > 0.65)
        & (d["tail_v"] > 0.65)
        & (d["slope_v"] > 0.45)
        & (margin > 0)
    )
    pause_bonus = 0.12 * reliability + 0.15 * margin + 0.1 * gap
    pause_score = d["pause"] / np.maximum(0.35, d["delay_min"]) + pause_bonus
    # Cap the influence of a conflicting global margin when local support is strong.
    faint_score = fit + reliability**2 + (0.4 - 0.25 * reliability) * margin
    polarity_score = fit + 0.25 * gap + 0.7 * margin
    return (
        np.column_stack([pause, faint, opposite]),
        np.column_stack([pause_score, faint_score, polarity_score]),
        reliability,
        fit,
    )


def policy(grid, d, frozen):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if len(p) != len(pred) or (np.diff(p) <= 0).any() or not np.array_equal(d["peaks"], p[ids]):
        raise ValueError("Invalid timeline or residual calls")
    limits = np.asarray(frozen["limits"])
    if limits.shape != (3,) or not np.isfinite(limits).all() or tuple(frozen["routes"]) != ROUTES:
        raise ValueError("Invalid calibration")
    gates, scores, reliability, fit = evidence(d)
    gates &= np.isfinite(scores)
    route = np.argmax(np.where(gates, scores - limits, -np.inf), axis=1)
    active = (gates & (scores > limits)).any(axis=1)
    fixed = evidence(dict(d, delay_min=np.full(len(ids), 0.95)))
    local = evidence(dict(d, margin=np.zeros(len(ids))))
    grids = {"previous": grid}
    for name, change in (
        ("fixed_pause", (fixed[0] & (fixed[1] > limits)).any(axis=1)),
        ("local_only", (local[0] & (local[1] > limits)).any(axis=1)),
        ("agreement", active & d["valid"] & (d["margin"] > 0)),
        ("strict", (gates & (scores > limits + 0.025)).any(axis=1)),
        ("adaptive", active),
    ):
        out = pred.copy()
        out[ids[change]] = 2
        grids[name] = (p, out)
    return grids, dict(
        d,
        eligible=gates.any(axis=1),
        route=route,
        reliability=reliability,
        local_fit=fit,
        score=scores[np.arange(len(ids)), route],
        limit=limits[route],
    )
