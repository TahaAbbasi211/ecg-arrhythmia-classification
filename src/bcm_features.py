"""Fit patient-local ridge discriminants on upstream beats and their neighbors."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter
from src.arr import unit
from src.ibv_features import nearest

EXTRA = (
    "context_ok n_seeds v_seeds context rhythm morphology recovery "
    "before after coupling_ratio pause_ratio balance instability timing_error "
    "shape_gap recovery_gap recovery_v recovery_n level width_ratio "
    "normal_pair prev_fit next_fit support_v support_n"
).split()


def ridge(x, n, v, ids):
    """Equal class weight, robust scale and fixed shrinkage with an unpenalized intercept."""
    a, b = x[n], x[v]
    mu = (np.median(a, axis=0) + np.median(b, axis=0)) / 2
    scale = np.maximum(0.05, (np.std(a, axis=0) + np.std(b, axis=0)) / 2)

    def design(values):
        return np.clip((values - mu) / scale, -4, 4)

    a, b = design(a), design(b)
    center = (a.mean(0) + b.mean(0)) / 2
    a, b = a - center, b - center
    gram = a.T @ a / len(a) + b.T @ b / len(b)
    coef = np.linalg.solve(gram + 0.6 * np.eye(gram.shape[0]), b.mean(0) - a.mean(0))
    return (design(x[ids]) - center) @ coef


def extract(signal, fs, q, calls, peaks):
    if len(calls) != len(q) or (np.diff(q) <= 0).any() or (np.diff(peaks) <= 0).any():
        raise ValueError("Invalid proposal or query timeline")
    values = np.zeros((len(peaks), len(EXTRA)))
    out = dict(zip(EXTRA, values.T, strict=True))
    if len(q) < 50 or not len(peaks):
        return out
    ids = nearest(q, peaks)
    aligned = abs(q[ids] - peaks) <= 7
    z = sosfiltfilt(butter(3, [1, 40], fs=fs, btype="bandpass", output="sos"), signal)
    sample = np.rint((q[:, None] / 360 + np.arange(-65, 111) / 250) * fs).astype(int)
    safe = (sample[:, 0] >= 0) & (sample[:, -1] < len(z))
    w = z[sample.clip(0, len(z) - 1)]
    center = 60 + abs(w[:, 60:71] - np.median(w[:, 40:90], axis=1)[:, None]).argmax(1)
    w = w[np.arange(len(q))[:, None], center[:, None] + np.arange(-60, 100)]
    core = w[:, 40:80]
    amp = np.ptp(core, axis=1)
    safe &= (amp > 1e-6) & (amp > 12 * np.median(abs(np.diff(w[:, :24], axis=1)), axis=1))
    short = unit(core)
    long = unit(w[:, 24:144])
    slope = unit(np.diff(core, axis=1))
    tail = unit(w[:, 76:156])
    left = np.searchsorted(q, q - 130, side="right").clip(1, len(q)) - 1
    right = np.searchsorted(q, q + 130).clip(0, len(q) - 1)
    pre, post = (q - q[left]) / 360, (q[right] - q) / 360
    safe &= (pre > 0.35) & (post > 0.35) & (pre < 2) & (post < 2)
    exclude = np.zeros(len(q), bool)
    exclude[ids[aligned]] = True
    norm = np.flatnonzero(safe & ~exclude & (calls == 0))
    vent = np.flatnonzero(safe & ~exclude & (calls == 2))
    if len(norm) < 40 or len(vent) < 6:
        return out

    def subset(index, size):
        return index[np.linspace(0, len(index) - 1, min(len(index), size), dtype=int)]

    norm, vent = subset(norm, 800), subset(vent, 300)
    # Use the same coordinates for queries and unlabeled examples.
    rr = median_filter(pre, size=31, mode="nearest").clip(0.4, 1.5)
    level = amp / np.maximum(np.median(amp[norm]), 1e-6)
    width = 1 / np.maximum(np.std(np.diff(short, axis=1), axis=1), 1e-5)
    width /= np.median(width[norm])

    def similarity(x):
        return x @ unit(np.median(x[norm], axis=0)), x @ unit(np.median(x[vent], axis=0))

    cn, cv = similarity(short)
    sn, sv = similarity(slope)
    ln, lv = similarity(long)
    tn, tv = similarity(tail)
    gap = 0.4 * (cv - cn) + 0.25 * (sv - sn) + 0.35 * (lv - ln)
    before, after = pre[left] / rr, post[right] / rr
    lratio, rratio = pre / rr, post / rr
    cycle = lratio + rratio
    variability = abs(before - 1) + abs(after - 1)
    timing_error = abs(lratio - np.median(lratio[vent])) + abs(rratio - np.median(rratio[vent]))
    rhythm = np.column_stack(
        [
            before,
            lratio,
            rratio,
            after,
            cycle,
            variability,
            timing_error,
            cn[left],
            cn[right],
            level[left],
            level[right],
            lratio - rratio,
        ]
    )
    shape = np.column_stack(
        [
            np.log(level.clip(0.1, 10)),
            width,
            cn,
            cv,
            sn,
            sv,
            ln,
            lv,
            gap,
            short.reshape(len(q), 10, 4).mean(2) * 2,
        ]
    )
    recovery = np.column_stack(
        [tn, tv, (w[:, 76:156] / amp.clip(1e-6)[:, None]).reshape(len(q), 10, 8).mean(2)]
    )
    scores = [
        ridge(x, norm, vent, ids)
        for x in (np.column_stack([rhythm, shape, recovery]), rhythm, shape, recovery)
    ]
    for j in np.flatnonzero(aligned & safe[ids]):
        i = ids[j]

        def support(index):
            close = (abs(lratio[index] - lratio[i]) < 0.09) & (abs(rratio[index] - rratio[i]) < 0.14)
            return int((long[index[close]] @ long[i] > 0.95).sum())

        pair = ((calls[[left[i], right[i]]] == 0) & safe[[left[i], right[i]]]).sum()
        values[j] = [
            1,
            len(norm),
            len(vent),
            *[s[j] for s in scores],
            before[i],
            after[i],
            lratio[i],
            rratio[i],
            cycle[i],
            variability[i],
            timing_error[i],
            gap[i],
            tv[i] - tn[i],
            tv[i],
            tn[i],
            level[i],
            width[i],
            pair,
            cn[left[i]],
            cn[right[i]],
            support(vent),
            support(norm),
        ]
    return out
