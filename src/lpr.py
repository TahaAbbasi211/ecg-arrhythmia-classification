"""Local rhythm and pre-QRS measurements on the frozen single-lead rescue timeline."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from src.psr_policy import policy
from src.rsn import normalize


def rhythm(p, b):
    """Assess prematurity over recent and subsequent 40 s windows on verified peaks."""
    out = np.zeros((len(p), 5))
    if not len(b["q"]):
        return out.T
    q = b["q"][b["safe"] & (b["height"] > 0.42) & (b["band1"] > 1.8)]
    if len(q) < 12:
        return out.T
    rr = np.diff(q, prepend=q[0])
    found = np.isin(p, q)
    i = np.searchsorted(q, p[found])
    start = np.searchsorted(q, q[i] - 40 * 360)
    end = np.searchsorted(q, q[i] + 40 * 360, side="right") - 1
    before = np.where(i - start >= 12, rr[i] * (i - start) / np.maximum(q[i] - q[start], 1), 0)
    future = np.where(end - i >= 12, rr[i] * (end - i) / np.maximum(q[end] - q[i], 1), 0)
    # Count similar short-long cycles, without padding at the record edges.
    offsets = np.r_[np.arange(-12, -1), np.arange(2, 13)]
    j = i[:, None] + offsets
    ok = (j >= 1) & (j + 1 < len(q))
    j = j.clip(1, len(q) - 2)
    same = ok & (abs(rr[j] - rr[i, None]) < 0.045 * 360) & (rr[j + 1] > 1.24 * rr[j])
    repeated = same.sum(1)
    triplet = (same[:, offsets == -3] | same[:, offsets == 3]).ravel()
    post = rr[np.minimum(i + 1, len(q) - 1)]
    out[found] = np.stack((before, future, repeated, triplet, rr[i] / np.maximum(post, 1)), axis=1)
    return out.T


def waves(x, fs, p):
    clean, _ = normalize(x, fs)
    filtered = sosfiltfilt(butter(3, [2, 18], fs=fs, btype="bandpass", output="sos"), clean)
    offsets = np.arange(-round(0.24 * fs), -round(0.07 * fs))
    i = np.rint(p * fs / 360).astype(int)
    w = filtered[(i[:, None] + offsets).clip(0, len(clean) - 1)]
    w -= w.mean(1, keepdims=True)
    norm = np.linalg.norm(w, axis=1)
    return w / np.maximum(norm[:, None], 1e-8), norm


def local_templates(p, w, norm, anchors, query):
    """Adapt temporal support to local anchor density, never use a query as its own anchor."""
    out = np.zeros((len(p), 6))
    ix = np.flatnonzero(anchors & (norm > 1e-6))
    if len(ix) < 12:
        return out.T
    for i in np.flatnonzero(query & (norm > 1e-6)):
        j = np.searchsorted(ix, i)
        left = ix[max(0, j - 16) : j]
        right = ix[j : j + 17]
        right = right[right != i][:16]
        left = left[p[i] - p[left] <= 90 * 360]
        right = right[p[right] - p[i] <= 90 * 360]
        if min(len(left), len(right)) < 6:
            continue
        parts = []
        for group in (left, right):
            t = np.median(w[group], axis=0)
            parts.append(t / max(np.linalg.norm(t), 1e-8))
        a, b = parts
        scores = np.array([a @ w[i], b @ w[i]])
        near = np.r_[left, right]
        stability = min(np.median(w[left] @ a), np.median(w[right] @ b))
        out[i] = [
            a @ b,
            stability,
            scores.min(),
            scores.max(),
            norm[i] / np.median(norm[near]),
            len(near),
        ]
    return out.T


def extract(x, fs, a, b):
    p, pred = policy(a)[0]["adaptive"]
    anchors = (
        a["valid"]
        & a["high"]
        & (a["corr"] > 0.95)
        & (abs(a["left"] - 1) < 0.12)
        & (abs(a["right"] - 1) < 0.12)
        & np.isin(pred, [0, 4])
        & (a["pred"] != 1)
    )
    query = a["valid"] & (
        (pred == 1)
        | (
            (pred == 4)
            & (a["pred"] == 4)
            & a["high"]
            & (a["corr"] > 0.9)
            & ((a["left"] < 0.9) | (a["l"] < 0.9))
        )
    )
    features = dict(zip(("recent", "future", "repeats", "triplet", "ratio"), rhythm(p, b), strict=True))
    local = local_templates(p, *waves(x, fs, p), anchors, query)
    features.update(
        zip(("agreement", "stability", "minimum", "maximum", "gain", "support"), local, strict=True)
    )
    return dict(a, **features, baseline=pred)
