"""Short-pause evidence from one lead and a fixed HBM timeline, without annotations."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter
from src.arr import unit

FIELDS = (
    "offset rate coupling pause before after variability width span amp shape slope pre post noise "
    "left right support peer fit_v nearby run run_rate run_cv run_width run_span run_shape "
    "run_amp_change run_exit run_entry run_flank"
).split()


def windows(signal, fs, p):
    z = sosfiltfilt(butter(3, [1, 40], fs=fs, btype="bandpass", output="sos"), signal)
    sample = np.rint((p[:, None] / 360 + np.arange(-76, 101) / 250) * fs).astype(int)
    safe = (sample[:, 0] >= 0) & (sample[:, -1] < len(z))
    w = z[sample.clip(0, len(z) - 1)]
    # Locate the highest concentration of slope energy within 64 ms of the detector.
    # A small central preference resolves ties on biphasic complexes.
    e = np.diff(w, axis=1) ** 2
    acc = np.column_stack([np.zeros(len(p)), np.cumsum(e, axis=1)])
    offset = np.arange(-16, 17)
    strength = (acc[:, 84 + offset] - acc[:, 68 + offset]) * (1 - 0.12 * (offset / 16) ** 2)
    return w, safe, offset[strength.argmax(1)]


def evidence(w, safe, offset, p, pred, adaptive=True):
    ids = np.flatnonzero(pred == 1)
    data = np.zeros((len(ids), len(FIELDS)))
    valid = np.zeros(len(ids), bool)
    rr = np.diff(p, prepend=p[0]) / 360
    w = w[np.arange(len(w))[:, None], 76 + offset[:, None] + np.arange(-54, 76)]
    core = w[:, 32:77]
    amp = np.ptp(core, axis=1)
    shape = unit(core)
    deriv = unit(np.diff(core, axis=1))
    long = unit(w[:, 24:104])
    e = np.diff(core, axis=1) ** 2
    cdf = e.cumsum(1) / e.sum(1, keepdims=True).clip(1e-10)
    width = 4 * ((cdf < 0.95).sum(1) - (cdf < 0.05).sum(1))
    noise = np.median(abs(np.diff(w[:, :20], axis=1)), axis=1) / amp.clip(1e-6)
    safe = safe & (amp > 1e-5) & (noise < 0.08) & (rr > 0.21) & (rr < 2.2)
    typical = median_filter(rr, size=51, mode="nearest").clip(0.35, 1.8)
    normal = safe & (pred == 0)
    anchors = np.flatnonzero(normal & np.roll(normal, 1) & (abs(rr / typical - 1) < 0.25))
    if len(anchors) < 20:
        return data, valid
    global_rate = np.median(rr[anchors])
    runs = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
    for indices in runs:
        first, last = indices[0], indices[-1]
        if first < 3 or last + 3 >= len(p):
            continue
        mid = np.searchsorted(anchors, (first + last) // 2)
        near = anchors[max(0, mid - 32) : mid + 32]
        rate = np.median(rr[near]) if adaptive else global_rate
        variation = np.median(abs(rr[near] / rate - 1))
        template = np.median(w[near], axis=0)
        ref = template[32:77]
        size = np.median(amp[near])
        span = max(4, np.median(width[near]))
        corr = shape @ unit(ref)
        rhythm = rr[indices] / rate
        episode = [
            len(indices),
            np.median(rhythm),
            np.std(rhythm) / np.mean(rhythm),
            np.median(width[indices]),
            np.median(width[indices]) / span,
            np.median(corr[indices]),
            np.ptp(amp[indices]) / size,
            rr[last + 1] / rate,
            rr[first - 1] / rate,
            min(corr[first - 1], corr[last + 1]),
        ]
        for j in indices:
            if not safe[j] or not safe[j - 1] or not safe[j + 1]:
                continue
            # Find recurring premature morphologies regardless of the previous classifier's label.
            ix = np.flatnonzero(
                safe
                & (abs(rr - rr[j]) < 0.055 * rate)
                & (rr < 0.75 * rate)
                & (rr > 0.26)
                & (abs(p - p[j]) > 720)
            )
            fit = long[ix] @ long[j]
            neighbors = ix[fit > 0.91]
            vfit = fit[pred[ix] == 2].max(initial=-1)
            diff = (w[j] - np.median(w[j, :16])) / amp[j] - (template - np.median(template[:16])) / size
            i = np.searchsorted(ids, j)
            data[i] = [
                offset[j] * 4,
                rate,
                rr[j] / rate,
                rr[j + 1] / rate,
                rr[j - 1] / rate,
                rr[j + 2] / rate,
                variation,
                width[j],
                width[j] / span,
                amp[j] / size,
                corr[j],
                deriv[j] @ unit(np.diff(ref)),
                np.std(diff[:32]),
                np.std(diff[77:]),
                noise[j],
                corr[j - 1],
                corr[j + 1],
                len(neighbors),
                fit.max(initial=-1),
                vfit,
                (abs(p[neighbors] - p[j]) < 360 * 120).sum(),
                *episode,
            ]
            valid[i] = True
    return data, valid


def extract(signal, fs, p, pred, variants=False):
    if (
        p.ndim != 1
        or pred.shape != p.shape
        or (np.diff(p) <= 0).any()
        or np.ndim(signal) != 1
        or not np.isfinite(fs)
        or fs <= 80
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid lead or beat grid")
    modes = ("adaptive", "unaligned", "global") if variants else ("adaptive",)
    count = int((pred == 1).sum())
    if not count or len(p) < 50 or len(signal) < 100 or not np.isfinite(signal).all():
        return {name: (np.zeros((count, len(FIELDS))), np.zeros(count, bool)) for name in modes}
    w, safe, shift = windows(signal, fs, p)
    return {
        name: evidence(
            w, safe, shift if name != "unaligned" else np.zeros_like(shift), p, pred, name != "global"
        )
        for name in modes
    }
