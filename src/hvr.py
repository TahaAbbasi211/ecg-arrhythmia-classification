"""Offline S-to-N decisions in locally irregular, weakly periodic rhythms."""

import numpy as np

from src.ace_guard import policy as baseline

FIELDS = (
    "scatter",
    "corr",
    "rr",
    "recent",
    "width",
    "lag",
    "local",
    "center",
    "score",
    "lower",
    "upper",
)
MIN_CALLS = 12


def windows(peaks, index, radius):
    """Evaluate contiguous RR windows, shifting the center inward near the ends."""
    rr = np.diff(peaks) / 360
    if radius < 10 or len(rr) < 2 * radius or not np.isfinite(rr).all() or (rr <= 0).any():
        raise ValueError("Invalid interval window")
    start = np.clip(index - radius, 0, len(rr) - 2 * radius)
    z = rr[start[:, None] + np.arange(2 * radius)]
    u = z / np.median(z, axis=1, keepdims=True)
    # The narrowest band containing one fifth of the intervals shrinks for repeated coupling.
    ordered = np.sort(u, axis=1)
    offset = int(np.ceil(0.2 * u.shape[1])) - 1
    width = (ordered[:, offset:] - ordered[:, :-offset]).min(1)
    mad = np.median(abs(u - 1), axis=1)
    c = np.clip(u, 0.45, 1.65)
    c -= c.mean(axis=1, keepdims=True)
    covariance = np.stack([np.mean(c[:, j:] * c[:, :-j], axis=1) for j in range(1, 6)])
    lag = np.abs(covariance).max(0) / (np.mean(c * c, axis=1) + 0.0001)
    score = width - 0.15 * lag - 0.20 * np.maximum(mad - 0.22, 0)
    return score, width, lag


def evidence(p, index, d):
    n = len(index)
    empty = np.zeros(n)
    result = dict(eligible=np.zeros(n, bool), **{k: empty for k in FIELDS[4:]})
    if n < MIN_CALLS or len(p) < 385 or np.median(d["scatter"]) < 0.10:
        return result
    broad, width, lag = windows(p, index, 192)
    local = windows(p, index, 64)[0]

    # Recompute patient context after removing each contiguous quarter of S calls.
    def context(mask):
        return 0.60 * np.median(broad[mask]) + 0.06 * np.clip(
            0.85 - np.median(d["similarity"][mask]), -0.15, 0.35
        )

    block = np.arange(n) * 4 // n
    centers = np.array([context(block != i) for i in range(4)])
    center = context(slice(None))
    shift = 0.20 * (local + broad)
    # A locally depleted RR or an isolated, unusually early coupling is insufficient.
    recent = np.median(d["recent"])
    floor = np.maximum(0.085, 0.55 * np.median(d["scatter"]))
    eligible = (
        (d["segment"] >= 0)
        & d["valid"]
        & ~d["protected"]
        & (d["corr"] > 0.95)
        & (d["ms"] < 0.5)
        & (d["rr"] >= 0.32)
        & ((d["rr"] >= 0.38) | (d["agreement"] > 0))
        & (d["scatter"] >= floor)
        & (d["recent"] > max(0.45, recent - 0.15))
        & (d["recent"] < min(0.85, recent + 0.15))
        & (local > 0)
        & (broad > 0)
        & (index >= 16)
        & (index < len(p) - 16)
    )
    return dict(
        eligible=eligible,
        width=width,
        lag=lag,
        local=local,
        center=np.full(n, center),
        score=shift + center,
        lower=shift + min(center, centers.min()),
        upper=shift + max(center, centers.max()),
    )


def observations(a, previous):
    grids, old = baseline(a, previous)
    p, pred = grids["adaptive"]
    index = np.flatnonzero(pred == 1)
    keep = ~old["correct"]
    if not np.array_equal(p[index], old["peaks"][keep]):
        raise ValueError("Misaligned S calls")
    d = {
        k: old[k][keep]
        for k in (
            "scatter",
            "corr",
            "rr",
            "recent",
            "segment",
            "valid",
            "protected",
            "ms",
            "similarity",
            "agreement",
        )
    }
    return (p, pred), dict(d, **evidence(p, index, d))


def cutoff(maxima):
    """Zero worst empirical error over arbitrary patient mixtures and context shifts."""
    values = np.asarray(maxima, float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite patient maxima")
    return float(max(0.05, np.ceil(values.max() * 1000) / 1000 + 0.003))


def decide(previous, d, limit):
    p, base = previous
    if not np.isfinite(limit) or limit < 0.05:
        raise ValueError("Invalid calibration")
    ix = np.flatnonzero(base == 1)

    def apply(field, margin=0):
        pred = base.copy()
        pred[ix[d["eligible"] & (d[field] > limit + margin)]] = 0
        return p, pred

    return dict(
        previous=previous,
        nominal=apply("score"),
        adaptive=apply("lower"),
        conservative=apply("lower", 0.01),
    )


def policy(a, frozen):
    previous, d = observations(a, frozen["previous"])
    return decide(previous, d, frozen["limit"]), d
