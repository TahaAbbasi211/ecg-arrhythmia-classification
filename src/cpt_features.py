"""Direct waveform measurements without patient labels or ventricular templates."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter
from src.arr import unit
from src.ibv_features import nearest

DIRECT = "duration flank_duration dispersion spread outer notch tail_power discordance bend neighbor_delta slope_delta flank_fit relative_span gain early_rr late_rr rr_sum surrounding".split()
NAMES = DIRECT + [f"profile_{i}" for i in range(24)]


def extract(x, fs, q, peaks):
    if (np.diff(q) <= 0).any() or (np.diff(peaks) <= 0).any() or fs <= 80:
        raise ValueError("Invalid timeline or sample rate")
    features = np.zeros((len(peaks), len(NAMES)))
    ok = np.zeros(len(peaks), bool)
    if len(q) < 12 or not len(peaks):
        return features, ok
    z = sosfiltfilt(butter(3, [1.5, 40], fs=fs, btype="bandpass", output="sos"), x)
    ids = nearest(q, peaks)
    samples = np.rint((q[:, None] / 360 + np.arange(-60, 100) / 250) * fs).astype(int)
    safe = (samples[:, 0] >= 0) & (samples[:, -1] < len(z))
    w = z[samples.clip(0, len(z) - 1)]
    center = 54 + abs(w[:, 54:67] - np.median(w[:, 25:95], axis=1)[:, None]).argmax(1)
    w = w[np.arange(len(q))[:, None], center[:, None] + np.arange(-48, 84)]
    w -= np.median(w[:, 8:20], axis=1)[:, None]
    core = w[:, 24:73]
    amp = np.ptp(core, axis=1)
    safe &= np.isfinite(w).all(1) & (amp > 1e-5)
    u = unit(core)
    diff = np.diff(u, axis=1)
    energy = diff**2
    total = energy.sum(1).clip(1e-8)
    cdf = np.cumsum(energy, axis=1) / total[:, None]

    def width(t):
        return 4 * ((cdf < 1 - t).sum(1) - (cdf < t).sum(1))

    span = width(0.05)
    dispersion = 1 / np.sqrt(total)
    outer = (energy[:, :12].sum(1) + energy[:, -12:].sum(1)) / total
    notch = np.abs(diff).sum(1) / np.ptp(u, axis=1).clip(1e-5)
    a = w / amp.clip(1e-5)[:, None]
    a *= np.where(a[:, 48] >= 0, 1, -1)[:, None]
    tail = a[:, 73:123]
    left = (np.searchsorted(q, q - 130, side="right") - 1).clip(0, len(q) - 1)
    right = np.searchsorted(q, q + 130).clip(0, len(q) - 1)
    pre, post = (q - q[left]) / 360, (q[right] - q) / 360
    rr = median_filter(pre, size=31, mode="nearest").clip(0.4, 1.5)

    def pair(v):
        return (v[left] + v[right]) / 2

    def dot(v, i, j):
        return (v[i] * v[j]).sum(1)

    def deviation(v):
        return 1 - 0.5 * (dot(v, left, slice(None)) + dot(v, right, slice(None)))

    direct = np.column_stack(
        [
            span,
            pair(span),
            dispersion,
            width(0.15),
            outer,
            notch,
            np.std(tail, axis=1),
            tail.mean(1),
            np.std(np.diff(diff, axis=1), axis=1),
            deviation(u),
            deviation(unit(diff)),
            dot(u, left, right),
            dispersion / pair(dispersion).clip(0.01),
            amp / pair(amp).clip(1e-5),
            pre / rr,
            post / rr,
            (pre + post) / rr,
            abs(pre[left] / rr - 1) + abs(post[right] / rr - 1),
        ]
    )
    profile = a[:, 24:120].reshape(len(q), 24, 4).mean(2)
    ok = (abs(q[ids] - peaks) <= 7) & (
        safe & safe[left] & safe[right] & (pre > 0.35) & (post > 0.35) & (pre < 2) & (post < 2)
    )[ids]
    features[ok] = np.column_stack([direct, profile])[ids[ok]]
    return features, ok
