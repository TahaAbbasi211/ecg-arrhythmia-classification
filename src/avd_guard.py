"""Separate artifact rejection, morphology verification and gap insertion."""

import numpy as np
from src.avd import FIELDS

ROUTES = ("smooth", "dense", "weak", "unstable", "broad", "narrow", "reject", "review", "gap")


def evidence(x, score):
    if (
        x.shape != (len(score), len(FIELDS))
        or score.ndim != 1
        or not np.isfinite(x).all()
        or not np.isfinite(score).all()
    ):
        raise ValueError("Invalid candidate scores")
    f = dict(zip(FIELDS, x.T, strict=True))
    q = f["type"]
    slope = f["slope_ratio"]
    focus = f["focus"]
    fit = f["v_fit"]
    contrast = f["advantage"]
    support = f["v_support"]
    weak = (q == 2) & (slope < 0.65) & (f["local_v"] > 0.05)
    delayed = (f["pre"] < 0.4) & (f["post"] > f["pre"])
    smooth = weak & delayed & (f["sharpness"] < 0.13) & (fit > 0.88)
    dense = (
        weak
        & ~smooth
        & (f["local_v"] > 0.2)
        & (f["pre"] < 0.56)
        & (f["post"] > f["pre"])
        & (f["v_fraction"] > 0.08)
    )
    # Stage two adds evidence from the local gain and recurring shapes.
    artifact = -score + 1.5 * np.clip((0.6 - slope) / 0.3, -1, 1) + np.clip((0.9 - focus) / 0.15, -1, 1)
    affinity = score + 2 * np.clip((fit - 0.86) / 0.13, -2, 1) + np.clip(contrast / 0.2, -1, 1)
    affinity += 0.5 * np.clip(support / 3, 0, 1) - np.clip(f["v_rate"] / 0.3, 0, 1)
    width, tail, amp, rate = f["width"], f["tail_fit"], f["amp_ratio"], f["v_rate"]
    # Guard transfers from predicted V anchors against normal-template collisions.
    normal = (q == 0) & (fit > 0.93) & (focus > 0.96) & (tail > 0.93) & (score > 0)
    broad = (
        normal
        & (width > 80)
        & (support < 8)
        & (rate < 0.10)
        & (amp < 1)
        & (contrast > 0.24)
        & (f["right_amp"] > 1.1)
    )
    narrow = normal & (width < 62) & (amp > 1.35) & (fit > 0.98) & (f["post"] < 0.25) & (support <= 8)
    strong = (
        (fit > 0.96)
        & (amp > 1.35)
        & (focus > 0.94)
        & (support >= 3)
        & (tail > 0.85)
        & (f["right_amp"] < 0.5)
    )
    reject = (
        (q == 4)
        & strong
        & (f["post"] < 0.32)
        & (f["left_type"] == 0)
        & (f["left_amp"] < 0.6)
        & (width < 80)
        & (rate < 0.08)
        & (f["v_fraction"] < 0.06)
        & (score > 2)
    )
    review = (
        (q == 6)
        & (fit > 0.95)
        & (width < 65)
        & (focus > 0.94)
        & (f["v_count"] < 100)
        & (f["right_amp"] < 0.6)
        & (f["n_fit"] < 0.5)
        & (score > 0)
    )
    gap = (
        (q == 5)
        & (fit > 0.60)
        & (contrast > 0.45)
        & (f["pre_rel"] < 0.73)
        & (f["cycle"] > 1.82)
        & (focus > 0.55)
        & (width >= 80)
        & (support <= 8)
        & (rate < 0.10)
        & (score > 0)
    )
    affinity = np.where(reject, score + 2 * amp - 4 * f["left_amp"], affinity)
    masks = [
        smooth,
        dense,
        weak & ~smooth & ~dense,
        (q == 2) & ~weak,
        broad,
        narrow,
        reject,
        review,
        gap,
    ]
    route = np.full(len(q), -1, int)
    for i, mask in enumerate(masks):
        route[mask] = i
    return route, np.where(q == 2, artifact, affinity)


def decisions(x, score, limits):
    limits = np.asarray(limits, float)
    if limits.shape != (len(ROUTES),) or not np.isfinite(limits).all():
        raise ValueError("Invalid route thresholds")
    route, value = evidence(x, score)
    margin = value - limits[route.clip(0)]
    return dict(route=route, value=value, margin=margin, active=(route >= 0) & (margin > 0))


def apply(grid, peaks, types, active):
    p, q = grid
    if (
        p.ndim != 1
        or q.shape != p.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
        or peaks.ndim != 1
        or types.shape != peaks.shape
        or active.shape != peaks.shape
        or active.dtype != bool
        or not np.isfinite(peaks).all()
        or not np.isin(types, [0, 2, 4, 5, 6]).all()
        or len(np.unique(peaks)) != len(peaks)
    ):
        raise ValueError("Invalid candidate timeline")
    existing = types != 5
    idx = np.searchsorted(p, peaks[existing])
    if (
        (idx >= len(p)).any()
        or not np.array_equal(p[idx], peaks[existing])
        or not np.array_equal(q[idx], types[existing])
    ):
        raise ValueError("Candidate not on comparator grid")
    updated = q.copy()
    selected = idx[active[existing]]
    updated[selected] = np.where(q[selected] == 2, 4, 2)
    extra = peaks[active & ~existing]
    if not len(extra):
        return p, updated
    right = np.searchsorted(p, extra)
    if (
        (right == 0).any()
        or (right == len(p)).any()
        or (extra - p[right - 1] <= 108).any()
        or (p[right] - extra <= 108).any()
        or (np.diff(np.sort(extra)) < 80).any()
    ):
        raise ValueError("Unsafe insertion")
    timeline = np.r_[p, extra]
    order = timeline.argsort()
    return timeline[order], np.r_[updated, np.full(len(extra), 2, int)][order]
