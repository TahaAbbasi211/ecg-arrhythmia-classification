"""Offline confirmation of classified R peaks. No annotation inputs at inference."""

import numpy as np
from scipy.ndimage import median_filter


def evidence(x, beats):
    """Use one full recording at a time. Windows are centered on sample 90."""
    x = np.asarray(x, dtype=np.float64)
    b = np.asarray(beats, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 84 or b.shape != (len(x), 200) or not len(x):
        raise ValueError("Expected 84 features and 200 samples per candidate")
    if not np.isfinite(b).all() or not np.isfinite(x).all() or (x[:, :2] <= 0).any():
        raise ValueError("Invalid input to peak verifier")
    q = b[:, 60:120]
    s = np.abs(np.diff(b, axis=1))
    core = s[:, 60:119]
    slope = core.max(1)
    span = np.ptp(q, axis=1)
    energy = np.linalg.norm(core, axis=1)
    sharp = abs(np.diff(q, n=2, axis=1)).max(1)
    eps = 1e-10
    extra = []
    for value in (span, slope, energy, sharp):
        local = median_filter(value, size=21, mode="nearest")
        extra.extend(
            (
                value / (np.quantile(value, 0.75) + eps),
                value / (local + eps),
                value / (np.maximum(np.roll(value, 1), np.roll(value, -1)) + eps),
            )
        )
        extra[-1][0] = value[0] / (value[min(1, len(x) - 1)] + eps)
        extra[-1][-1] = value[-1] / (value[max(0, len(x) - 2)] + eps)
    extra.extend(
        (
            slope / (span + eps),
            sharp / (slope + eps),
            energy / (span + eps),
            np.abs(core.argmax(1) - 29),
            np.abs(q.argmax(1) - 30),
            np.abs(q.argmin(1) - 30),
            (s[:, :60].max(1) + s[:, 119:].max(1)) / (slope + eps),
        )
    )
    for radius in (8, 16, 24, 36):
        inside = s[:, 90 - radius : 90 + radius]
        extra.extend(
            (
                inside.max(1) / (slope + eps),
                np.linalg.norm(inside, axis=1) / (np.linalg.norm(s, axis=1) + eps),
            )
        )
    prev, nxt = x[:, 0], x[:, 1]
    typical = median_filter(prev, size=15, mode="nearest")
    extra.extend(((prev + nxt) / (typical + eps), np.minimum(prev, nxt), prev / (prev + nxt)))
    return np.column_stack((x[:, :14], x[:, 20], x[:, 66:75], *extra)).astype("float32")


def reject(labels, risks, threshold, scope):
    """Return a mask only. Preserve the original RR context of retained calls."""
    labels = np.asarray(labels)
    risk = np.asarray(risks)
    if labels.ndim != 1 or labels.shape != risk.shape or not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Invalid labels")
    if not 0 < threshold <= 1 or not ((risk >= 0) & (risk <= 1)).all():
        raise ValueError("Invalid false peak scores")
    if scope not in ("S", "all"):
        raise ValueError("Invalid scope")
    return (risk >= threshold) & ((labels == 1) if scope == "S" else True)


def confirm(labels, shape, timing, z, rules, mode):
    """S-only suppression, optionally extended to all labels at a separate threshold."""
    labels = np.asarray(labels)
    if mode == "none":
        return np.zeros(len(labels), bool)
    if mode not in ("S", "all"):
        raise ValueError("Invalid mode")
    if z.shape != (len(labels), 54) or not np.isfinite(z).all():
        raise ValueError("Invalid verifier features")
    out = np.zeros(len(labels), bool)
    for scope in ("S", "all") if mode == "all" else ("S",):
        rule = rules[scope]
        mask = reject(labels, shape, rule["shape"], scope)
        if rule["timing"] > 0:
            mask &= reject(labels, timing, rule["timing"], scope)
        mask &= z[:, 27] <= rule["slope"]
        out |= mask
    return out
