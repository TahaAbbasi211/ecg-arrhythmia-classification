"""Offline review of retained supraventricular calls. No reference labels at inference."""

import numpy as np
from src.lqr_policy import model_score

INPUTS = ["cycle", "share", "control_distance", "ventricular_distance", "penalty"]
FIELDS = INPUTS + [
    "coupling",
    "pause",
    "nearby",
    "median_coupling",
    "coupling_mad",
    "median_pause",
    "pause_mad",
    "median_penalty",
    "median_control",
]


def features(peaks, values):
    """One recording at a time. Summarize nearby S calls within two minutes on each side."""
    if (
        peaks.ndim != 1
        or not np.issubdtype(peaks.dtype, np.signedinteger)
        or (peaks < 0).any()
        or (np.diff(peaks) <= 0).any()
        or values.shape != (len(peaks), len(INPUTS))
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values[:, 1] > 1).any()
    ):
        raise ValueError("Invalid S call sequence")
    cycle, share, control, _, penalty = values.T
    pre = cycle * share
    post = cycle - pre
    left = np.searchsorted(peaks, peaks - 120 * 360)
    right = np.searchsorted(peaks, peaks + 120 * 360, side="right")
    context = np.empty((len(peaks), 6))
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        local = slice(a, b)
        m, n = np.median(pre[local]), np.median(post[local])
        context[i] = (
            m,
            np.median(abs(pre[local] - m)),
            n,
            np.median(abs(post[local] - n)),
            np.median(penalty[local]),
            np.median(control[local]),
        )
    return np.column_stack([values, pre, post, right - left - 1, context])


def review(x, model):
    """Low S support triggers a review flag, never an automatic N diagnosis."""
    if (
        model["fields"] != FIELDS
        or not np.isfinite(model["limit"])
        or x.ndim != 2
        or x.shape[1] != len(FIELDS)
    ):
        raise ValueError("Incompatible review model or features")
    score = model_score(x, model["tree"])
    return score, (score < model["limit"]) & (x[:, 0] > 0)


def shadow(grid, peaks, flags):
    """Simulate S -> X only where a CLD S survives on the final timeline."""
    p, q = grid
    if (
        p.ndim != 1
        or q.shape != p.shape
        or (np.diff(p) <= 0).any()
        or not np.isfinite(p).all()
        or not np.isin(q, [0, 1, 2, 3, 4, 6]).all()
        or peaks.ndim != 1
        or (np.diff(peaks) <= 0).any()
        or flags.shape != peaks.shape
        or flags.dtype != bool
    ):
        raise ValueError("Invalid beat grid or flags")
    idx = np.searchsorted(p, peaks)
    if (idx >= len(p)).any() or not np.array_equal(p[idx], peaks):
        raise ValueError("Missing CLD peaks")
    out = q.copy()
    out[idx[flags & (q[idx] == 1)]] = 4
    return p.copy(), out
