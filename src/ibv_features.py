"""Align isolated S calls to upstream proposals and inspect three time scales."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter
from src.arr import unit

MEASURES = (
    "offset pre post left right regular height band jitter call rate seeds "
    "normal wide slope broad v_short v_wide v_slope peers coupling repeat local"
).split()


def nearest(q, p):
    if (np.diff(q) <= 0).any() or (np.diff(p) <= 0).any() or not len(q):
        raise ValueError("Invalid detection times")
    i = np.searchsorted(q, p).clip(0, len(q) - 1)
    j = np.maximum(0, i - 1)
    return np.where(abs(q[j] - p) < abs(q[i] - p), j, i)


def extract(signal, fs, a, peaks):
    q = a["q"]
    n = len(peaks)
    values = np.zeros((n, len(MEASURES)))
    desc = np.zeros((n, 48))
    valid = np.zeros(n, bool)
    result = dict(zip(MEASURES, values.T, strict=True), shape=desc, valid=valid)
    if not n or not len(q):
        return result
    idx = nearest(q, peaks)
    z = sosfiltfilt(butter(3, [1.5, 40], fs=fs, btype="bandpass", output="sos"), signal)
    sample = np.rint((q[:, None] / 360 + np.arange(-60, 100) / 250) * fs).astype(int)
    use = a["safe"] & (sample[:, 0] >= 0) & (sample[:, -1] < len(z)) & (a["jitter"] < 0.08)
    w = z[sample.clip(0, len(z) - 1)]
    # Recenter at the dominant deflection within 20 ms of the proposal.
    center = 55 + np.argmax(abs(w[:, 55:66] - np.median(w[:, 25:95], axis=1)[:, None]), axis=1)
    w = w[np.arange(len(q))[:, None], center[:, None] + np.arange(-48, 88)]
    short = unit(w[:, 32:64])
    wide = unit(w[:, 16:112])
    slope = unit(np.diff(w[:, 32:64], axis=1))
    amp = np.ptp(w[:, 32:64], axis=1)
    use &= (amp > 1e-6) & (a["band1"] > 2)
    rr = np.maximum(0.3, median_filter(a["pre"], size=41, mode="nearest"))
    # Ignore an immediate short secondary deflection when estimating the pause.
    after = np.searchsorted(q, q + round(0.36 * 360)).clip(0, len(q) - 1)
    post = (q[after] - q) / 360
    pre = a["pre"]
    left, r = pre / rr, post / rr
    regular = (left > 0.84) & (left < 1.16) & (a["call"] == 0) & use
    early = use & (left > 0.36) & (left < 0.90) & (r > 1.01) & (r < 1.85)
    ventricular = early & (a["call"] == 2)
    norm = np.flatnonzero(regular)
    if len(norm) < 30:
        return result
    for row, i in enumerate(idx):
        off = abs(q[i] - peaks[row])
        if off > 7 or not use[i] or i < 4 or i + 4 >= len(q):
            continue
        j = np.searchsorted(norm, i)
        near = norm[max(j - 32, 0) : j + 32]
        near = near[near != i]
        normal = unit(np.median(short[near], axis=0))
        template = unit(np.median(wide[near], axis=0))
        direction = unit(np.median(slope[near], axis=0))
        sign = 1 if normal.max() >= -normal.min() else -1
        height = amp[i] / np.median(amp[near])
        around = abs(q - q[i]) > 0
        similar = early & around & (abs(left - left[i]) < 0.09) & (abs(r - r[i]) < 0.18)
        vs = np.flatnonzero(ventricular & around)
        fits = wide[vs] @ wide[i]
        best = vs[np.argmax(fits)] if len(vs) else i
        others = np.flatnonzero(similar)
        local = np.r_[left[i - 4 : i], left[i + 2 : i + 5]]
        values[row] = [
            off,
            pre[i],
            post[i],
            left[i],
            r[i],
            np.median(abs(local - 1)),
            height,
            a["band1"][i],
            a["jitter"][i],
            a["call"][i],
            ventricular.sum() / len(q),
            len(vs),
            short[i] @ normal,
            wide[i] @ template,
            slope[i] @ direction,
            np.std(np.diff(short[i])) / max(np.std(np.diff(normal)), 1e-5),
            short[i] @ short[best] if len(vs) else 0,
            fits.max(initial=0),
            slope[i] @ slope[best] if len(vs) else 0,
            len(others),
            (similar & ventricular).sum(),
            (wide[others] @ wide[i] > 0.95).sum(),
            (abs(q[others] - q[i]) < 30 * 360).sum(),
        ]
        desc[row] = (
            sign
            * np.r_[
                short[i].reshape(16, 2).mean(1) * np.sqrt(2),
                wide[i].reshape(16, 6).mean(1) * np.sqrt(6),
                (wide[i] - template).reshape(16, 6).mean(1) * np.sqrt(6),
            ]
        )
        valid[row] = True
    return result
