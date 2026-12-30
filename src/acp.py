"""Patient-specific coupling, pre-QRS morphology modes and temporal support."""

import numpy as np
from sklearn.cluster import KMeans
from src.lpr import waves
from src.lpr_isolated import policy

TIMING = (
    "short",
    "coupling",
    "long",
    "past",
    "ahead",
    "scatter",
    "coverage",
    "return_ratio",
    "nearby",
    "repeat",
)
SHAPE = ("similarity", "compact", "members", "local", "before", "after", "scale", "margin")


def timing(peaks, b):
    """Scale the coupling interval to the upper quartile of neighboring RRs."""
    values = np.zeros((len(peaks), len(TIMING)))
    if not len(b["q"]):
        return values.T
    q = b["q"][b["safe"] & (b["height"] > 0.42) & (b["band1"] > 1.8)]
    rr = np.diff(q, prepend=0) / 360
    for j in np.flatnonzero(np.isin(peaks, q)):
        i = np.searchsorted(q, peaks[j])
        if i == 0 or i + 1 >= len(q):
            continue
        left = rr[max(1, i - 48) : i]
        right = rr[i + 1 : i + 49]
        window = np.r_[left[-15:], right[:15]]
        if len(window) < 12:
            continue

        def relative(x):
            return rr[i] / np.quantile(x, 0.75) if len(x) >= 6 else 0.0

        median = np.median(window)
        nearby = np.r_[left[-12:-1], right[1:12]]
        neighbors = abs(nearby - rr[i]) < max(0.025, 0.05 * median)
        values[j] = [
            relative(np.r_[left[-8:], right[:8]]),
            relative(window),
            relative(np.r_[left, right]),
            relative(left[-15:]),
            relative(right[:15]),
            np.median(abs(window - median)) / median,
            len(window),
            rr[i + 1] / median,
            neighbors.sum(),
            (np.abs(nearby / median - 1) > 0.15).mean(),
        ]
    return values.T


def modes(p, w, norm, anchors, query):
    """Fit spherical templates to regular beats. Validate them in time around each S."""
    result = np.zeros((len(query), len(SHAPE)))
    ix = np.flatnonzero(anchors & (norm > 1e-6))
    if len(ix) < 30 or not len(query):
        return result.T
    count = min(4, len(ix) // 30)
    sample = w[ix]
    count = min(count, len(np.unique(sample, axis=0)))
    labels = KMeans(n_clusters=count, n_init=3, random_state=42).fit_predict(sample)
    centers = np.array([np.median(sample[labels == j], axis=0) for j in np.unique(labels)])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    scores = w[query] @ centers.T
    best = np.argmax(scores, axis=1)
    for j, label in enumerate(np.unique(labels)):
        group = ix[labels == label]
        corr = w[group] @ centers[j]
        quality = np.median(corr)
        for row in np.flatnonzero(best == j):
            i = query[row]
            if norm[i] <= 1e-6:
                continue
            delta = (p[group] - p[i]) / 360
            close = abs(delta) <= 90
            matched = close & (w[group] @ w[i] > 0.80)
            alternative = np.max(np.delete(scores[row], j)) if len(centers) > 1 else -1.0
            result[row] = [
                scores[row, j],
                quality,
                len(group),
                close.sum(),
                (matched & (delta < 0)).sum(),
                (matched & (delta > 0)).sum(),
                norm[i] / np.median(norm[group]),
                scores[row, j] - alternative,
            ]
    return result.T


def extract(x, fs, a, b):
    p, pred = policy(a)[0]["adaptive"]
    query = np.flatnonzero(pred == 1)
    anchors = (
        a["valid"]
        & a["high"]
        & (a["corr"] > 0.95)
        & (abs(a["left"] - 1) < 0.12)
        & (abs(a["right"] - 1) < 0.12)
        & np.isin(pred, [0, 4])
        & (a["pred"] != 1)
    )
    features = dict(zip(TIMING, timing(p[query], b), strict=True))
    values = modes(p, *waves(x, fs, p), anchors, query) if len(query) else np.zeros((len(SHAPE), 0))
    features.update(zip(SHAPE, values, strict=True))
    for name in (
        "valid",
        "high",
        "corr",
        "ratio",
        "l",
        "r",
        "rr",
        "mad",
        "recent",
        "future",
        "pcorr",
        "amp",
        "agreement",
        "stability",
        "minimum",
        "maximum",
        "gain",
        "support",
        "ms",
        "mv",
        "pv",
        "repeats",
        "noise",
    ):
        features[name] = a[name][query]
    return dict(p=p, pred=pred, query=query, dense=a["dense"], coherence=a["coherence"], **features)
