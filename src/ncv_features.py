"""Label-free local RR calibration and lag-tolerant morphology trajectories."""

import numpy as np
from scipy.ndimage import median_filter
from src.arr import unit
from src.spv_features import FIELDS as BASE, windows

EXTRA = (
    "rr rr_scale early following previous recovery phase premature late_z return_z "
    "two_before one_before query one_after two_after tail relative_amp "
    "matches shape_match context_match v_match v_count phase_match"
).split()
FIELDS = BASE + EXTRA


def best_match(w, reference):
    # Maximize morphology similarity independently of peak location within +/-24 ms.
    shifts = np.arange(-6, 7)
    a = w[:, 76 + shifts[:, None] + np.arange(-22, 23)]
    b = reference[54:99]
    qrs = unit(a) @ unit(b)
    slope = unit(np.diff(a, axis=2)) @ unit(np.diff(b))
    return (0.70 * qrs + 0.30 * slope).max(1)


def track(signal, fs, p, pred, x, ok):
    ids = np.flatnonzero(pred == 1)
    if (
        p.ndim != 1
        or p.shape != pred.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
        or not np.isfinite(fs)
        or fs <= 80
        or np.ndim(signal) != 1
        or x.shape != (len(ids), len(BASE))
        or ok.shape != (len(ids),)
        or ok.dtype != bool
    ):
        raise ValueError("Invalid signal or residual grid")
    data = np.zeros((len(ids), len(EXTRA)))
    valid = np.zeros(len(ids), bool)
    if len(p) < 50 or not len(ids) or len(signal) < 100 or not np.isfinite(signal).all():
        return np.column_stack([x, data]), valid
    w, safe, _ = windows(signal, fs, p)
    amp = np.ptp(w[:, 54:99], axis=1)
    rr = np.diff(p, prepend=p[0]) / 360
    safe &= (amp > 1e-5) & (rr > 0.21) & (rr < 2.1)
    rolling = median_filter(rr, size=41, mode="nearest").clip(0.35, 1.8)
    normal = safe & (pred == 0)
    anchors = np.flatnonzero(normal & np.roll(normal, 1) & (abs(rr / rolling - 1) < 0.25))
    if len(anchors) < 24:
        return np.column_stack([x, data]), valid
    for i, j in enumerate(ids):
        if not ok[i] or j < 3 or j + 3 >= len(p) or not safe[j - 2 : j + 3].all():
            continue
        mid = np.searchsorted(anchors, j)
        near = anchors[max(0, mid - 36) : mid + 36]
        near = near[abs(near - j) > 2]
        if len(near) < 12:
            continue
        intervals = rr[near]
        rate = np.median(intervals)
        scale = max(0.025 * rate, 1.4826 * np.median(abs(intervals - rate)))
        before, early, post, after = rr[j - 1 : j + 3] / rate
        template = np.median(w[near], axis=0)
        trace = best_match(w[j - 2 : j + 3], template)
        tail = unit(w[j, 99:145]) @ unit(template[99:145])
        # Retrieve separate early beats at comparable absolute coupling or local rate.
        rel = rr / rolling
        mask = (
            safe
            & np.roll(safe, -1)
            & np.roll(safe, 1)
            & (rel < 0.84)
            & (abs(p - p[j]) > 720)
            & ((abs(rr - rr[j]) < 0.075) | (abs(rel - early) < 0.055))
        )
        idx = np.flatnonzero(mask)
        idx = idx[(idx > 0) & (idx + 1 < len(p))]
        match = best_match(w[idx], w[j])
        similar = match > 0.90
        peers = idx[similar]
        context = 0.0
        phase_match = 0
        if len(peers):
            sides = np.minimum(best_match(w[peers - 1], w[j - 1]), best_match(w[peers + 1], w[j + 1]))
            phase = abs((rr[peers] + rr[peers + 1]) / rolling[peers] - early - post)
            context = (0.65 * match[similar] + 0.35 * sides).max()
            phase_match = ((phase < 0.13) & (sides > 0.85)).sum()
        v = pred[idx] == 2
        data[i] = [
            rate,
            scale / rate,
            early,
            post,
            before,
            after,
            early + post,
            (rate - rr[j]) / scale,
            (rr[j + 1] - rate) / scale,
            max(abs(rr[j - 1] - rate), abs(rr[j + 2] - rate)) / scale,
            *trace,
            tail,
            amp[j] / np.median(amp[near]),
            len(peers),
            match.max(initial=-1),
            context,
            match[v].max(initial=-1),
            (similar & v).sum(),
            phase_match,
        ]
        valid[i] = True
    return np.column_stack([x, data]), valid
