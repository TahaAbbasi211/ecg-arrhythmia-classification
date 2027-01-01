"""Offline local morphology prototypes using only the preceding predictions."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.distance import cdist
from src.arr import unit

VIEWS = ("distance_v", "distance_n", "votes", "alternating", "density", "v_modes", "n_modes")


def centers(z, limit):
    """Split the most dispersed cluster at its median along its longest axis."""
    groups = [z]
    while len(groups) < limit:
        dispersion = [g.var(axis=0).max() if len(g) >= 6 else 0 for g in groups]
        if max(dispersion) < 0.0025:
            break
        a = groups.pop(int(np.argmax(dispersion)))
        order = np.argsort(a[:, a.var(axis=0).argmax()], kind="stable")
        groups.extend(np.array_split(a[order], 2))
    return np.stack([np.median(g, axis=0) for g in groups])


def match(signal, fs, p, pred, limit=12):
    if (
        p.ndim != 1
        or p.shape != pred.shape
        or (np.diff(p) <= 0).any()
        or np.ndim(signal) != 1
        or not np.isfinite(fs)
        or fs <= 80
        or limit < 1
    ):
        raise ValueError("Invalid timeline or prototype inputs")
    ids = np.flatnonzero(pred == 1)
    result = np.zeros((len(ids), len(VIEWS)))
    valid = np.zeros(len(ids), bool)
    if not len(ids) or len(p) < 50 or len(signal) < 100 or not np.isfinite(signal).all():
        return result, valid
    filtered = sosfiltfilt(butter(3, [1, 40], fs=fs, btype="bandpass", output="sos"), signal)
    indices = np.rint((p[:, None] / 360 + np.arange(-48, 96) / 250) * fs).astype(int)
    safe = (indices[:, 0] >= 0) & (indices[:, -1] < len(signal))
    w = filtered[indices.clip(0, len(signal) - 1)]
    center = 42 + abs(w[:, 42:55] - np.median(w[:, 23:73], axis=1)[:, None]).argmax(1)
    w = w[np.arange(len(p))[:, None], center[:, None] + np.arange(-36, 82)]
    amp = np.ptp(w[:, 16:57], axis=1)
    rr = np.diff(p, prepend=p[0]) / 360
    post = np.roll(rr, -1)
    scale = median_filter(rr, size=41, mode="nearest").clip(0.35, 1.6)
    safe &= (amp > 1e-5) & (rr > 0.22) & (rr < 2) & (post > 0.22) & (post < 2)
    v, n = [np.flatnonzero(safe & (pred == c)) for c in (2, 0)]
    if len(v) < 4 or len(n) < 32:
        return result, valid
    z = np.column_stack(
        [
            unit(w[:, 16:57]),
            0.5 * unit(np.diff(w[:, 16:57], axis=1)),
            0.6 * unit(w),
            0.35 * unit(w[:, 57:]),
            0.4 * np.log(amp.clip(1e-5)),
            0.9 * rr / scale,
            0.7 * post / scale,
        ]
    )
    valid = safe[ids] & (ids >= 6) & (ids + 6 < len(p))
    q = ids[valid]
    if not len(q):
        return result, valid
    bv, bn = centers(z[v], limit), centers(z[n], limit)
    dv, dn = [cdist(z[q], b).min(axis=1) for b in (bv, bn)]
    # Count support in a recurring short-long episode without using any revised calls.
    neighbors = q[:, None] + np.array([-6, -4, -2, 2, 4, 6])
    agrees = (abs(rr[neighbors] - rr[q, None]) < 0.10 * scale[q, None]) & (
        abs(post[neighbors] - post[q, None]) < 0.16 * scale[q, None]
    )
    votes = ((pred[neighbors] == 2) & agrees & safe[neighbors]).sum(1)
    density = (pred[q[:, None] + np.arange(-6, 7)] == 2).sum(1)
    result[valid] = np.column_stack(
        [dv, dn, votes, agrees.sum(1), density, np.full(len(q), len(bv)), np.full(len(q), len(bn))]
    )
    return result, valid
