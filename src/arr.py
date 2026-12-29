"""Blind, offline RR and morphology evidence for recovered single-lead events."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter
from src.rsn import timelines, normalize, verify, isolated


FIELDS = (
    "pre",
    "post",
    "sum",
    "rr",
    "scatter",
    "previous",
    "following",
    "short_local",
    "pre_raw",
    "post_raw",
    "pre_seconds",
    "post_seconds",
    "relative_change",
    "similarity",
    "slope_similarity",
    "amplitude_ratio",
    "local_similarity",
    "template_support",
    "call_n",
    "call_s",
    "call_v",
    "contrast",
    "concentration",
    "amplitude",
    "votes",
)


def reconstruct(p):
    """Correct multi-cycle gaps only in the clock estimate. Never generate peaks."""
    if len(p) < 3 or (np.diff(p) <= 0).any():
        raise ValueError("Expected increasing peaks")
    d = np.diff(p).astype(float)
    rr = median_filter(d, size=31, mode="reflect").clip(120, 540)
    for _ in range(2):
        multiple = np.rint(d / rr).clip(1, 4)
        plausible = np.abs(d / multiple - rr) <= 0.15 * rr
        adjusted = np.where(plausible, d / multiple, d)
        stable = (adjusted >= 0.78 * rr) & (adjusted <= 1.22 * rr)
        rr = median_filter(np.where(stable, adjusted, rr), size=15, mode="reflect")
    scale = np.r_[rr[0], rr]
    pre = np.r_[d[0], d] / scale
    post = np.r_[d, d[-1]] / scale
    dispersion = median_filter(np.abs(pre - 1), size=25, mode="reflect")
    return pre, post, scale, dispersion


def unit(x):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def templates(clean, fs, p, anchors):
    """Compare with robust patient and local templates from regular strong complexes."""
    band = sosfiltfilt(butter(3, [4, 38], fs=fs, btype="bandpass", output="sos"), clean)
    pos = np.rint(p * fs / 360).astype(int)
    offsets = np.arange(-round(0.09 * fs), round(0.09 * fs) + 1)
    w = band[(pos[:, None] + offsets).clip(0, len(clean) - 1)]
    shape = unit(w)
    amplitude = np.ptp(w, axis=1)
    if anchors.sum() < 20:
        return np.zeros((len(p), 5))
    ref = unit(np.median(shape[anchors], axis=0))
    slope = unit(np.diff(ref))
    relative = amplitude / max(np.median(amplitude[anchors]), 1e-8)
    local = np.zeros(len(p))
    count = np.zeros(len(p))
    for start in range(0, len(p), 128):
        left, right = max(0, start - 64), min(len(p), start + 192)
        ix = slice(start, start + 128)
        bank = shape[left:right][anchors[left:right]]
        nearby = unit(np.median(bank, axis=0)) if len(bank) >= 12 else ref
        local[ix] = shape[ix] @ nearby
        count[ix] = len(bank)
    return np.column_stack((shape @ ref, unit(np.diff(shape)) @ slope, relative, local, count))


def features(signal, fs, a, simulate=False):
    """Return the paired selective grid and positions of unresolved additions."""
    clean, veto = normalize(signal, fs)
    if simulate:
        q = a["p"]
        a = dict(
            q=q,
            calls=a["pred"],
            p=np.empty(0, int),
            pred=np.empty(0, int),
            old_veto=np.empty(0, bool),
            **verify(clean, veto, fs, q),
        )
    grids = timelines(a)
    final, labels = grids["selective"]
    empty = (final, labels, np.empty(0, int), np.empty((0, len(FIELDS))))
    if "q" not in a:
        return empty
    # The verified grid retains lower-confidence neighbours for RR context.
    all_p, _ = grids["verified"]
    p = all_p[isolated(all_p, a["p"])]
    if len(p) < 32:
        return empty
    q = a["q"]
    j = np.searchsorted(q, p)
    np.testing.assert_array_equal(q[j], p)
    pre, post, scale, dispersion = reconstruct(p)
    calls = a["calls"][j]
    anchors = (np.abs(pre - 1) < 0.1) & (np.abs(post - 1) < 0.15) & (calls == 0) & (a["votes"][j] >= 10)
    morphology = templates(clean, fs, p, anchors)
    left = np.r_[0, np.diff(p)]
    right = np.r_[np.diff(p), 0]
    raw = np.diff(q, prepend=q[0], append=q[-1])
    rr = np.column_stack(
        (
            pre,
            post,
            pre + post,
            scale / 360,
            dispersion,
            np.r_[1, pre[:-1]],
            np.r_[post[1:], 1],
            median_filter(pre, 9),
            raw[j] / scale,
            raw[j + 1] / scale,
            left / 360,
            right / 360,
            pre / np.maximum(post, 0.1),
        )
    )
    model = np.column_stack(
        (
            calls == 0,
            calls == 1,
            calls == 2,
            *(a[k][j] for k in ("contrast", "concentration", "amplitude", "votes")),
        )
    )
    x = np.column_stack((rr, morphology, model))
    ids = np.flatnonzero((labels == 4) & isolated(final, a["p"]))
    loc = np.searchsorted(p, final[ids])
    np.testing.assert_array_equal(p[loc], final[ids])
    valid = (
        (loc > 0)
        & (loc < len(p) - 1)
        & (left[loc] >= 90)
        & (right[loc] >= 90)
        & (left[loc] <= 540)
        & (right[loc] <= 540)
    )
    return final, labels, ids[valid], x[loc[valid]]
