"""Direct-cycle timing and local morphology residuals for native ECG queries."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter
from src.arr import unit

SHAPE = "width width_rel energy_rel amp qrs slope pre_fit post_fit pre_error post_error noise next_shape prev_shape".split()
RHYTHM = "coupling pause cycle before after scatter variability deviation".split()
AUX = "echo count regular near_v near_n matched_v matched_n v_rate".split()
NAMES = SHAPE + RHYTHM + [f"residual_{i}" for i in range(24)]
FIELDS = NAMES + AUX


def extract(x, fs, q, calls, peaks):
    if len(calls) != len(q) or (np.diff(q) <= 0).any() or (np.diff(peaks) <= 0).any() or fs <= 80:
        raise ValueError("Invalid timeline or sample rate")
    data = np.zeros((len(peaks), len(FIELDS)))
    ok = np.zeros(len(peaks), bool)
    idx = np.searchsorted(q, peaks)
    if (idx >= len(q)).any() or not np.array_equal(q[idx], peaks):
        raise ValueError("Missing query")
    if len(q) < 50 or not len(peaks):
        return data, ok
    z = sosfiltfilt(butter(3, [1, 40], fs=fs, btype="bandpass", output="sos"), x)
    samples = np.rint((q[:, None] / 360 + np.arange(-72, 106) / 250) * fs).astype(int)
    safe = (samples[:, 0] >= 0) & (samples[:, -1] < len(z))
    w = z[samples.clip(0, len(z) - 1)]
    center = 66 + abs(w[:, 66:79] - np.median(w[:, 47:97], axis=1)[:, None]).argmax(1)
    w = w[np.arange(len(q))[:, None], center[:, None] + np.arange(-60, 96)]
    core = w[:, 40:81]
    amp = np.ptp(core, axis=1)
    safe &= np.isfinite(w).all(1) & (amp > 1e-5)
    noise = np.median(abs(np.diff(w[:, :20], axis=1)), axis=1) / amp.clip(1e-5)
    short = unit(core)
    deriv = np.diff(short, axis=1)
    slope = unit(deriv)
    energy = np.sum(deriv**2, axis=1).clip(1e-8)
    cdf = np.cumsum(deriv**2, axis=1) / energy[:, None]
    width = 4 * ((cdf < 0.95).sum(1) - (cdf < 0.05).sum(1))
    w = (w - np.median(w[:, 22:38], axis=1)[:, None]) / amp.clip(1e-5)[:, None]
    long = unit(w[:, 32:136])
    rr = np.r_[0, np.diff(q) / 360]
    post = np.r_[rr[1:], 0]
    typical = median_filter(rr, size=41, mode="nearest").clip(0.35, 1.6)
    safe &= (rr > 0.22) & (rr < 2) & (post > 0.22) & (post < 2) & (noise < 0.08)
    other = safe.copy()
    other[idx] = False
    regular = other & (calls == 0) & (abs(rr / typical - 1) < 0.18) & (abs(post / typical - 1) < 0.18)
    norm = np.flatnonzero(regular)
    if len(norm) < 32:
        return data, ok
    v = other & (calls == 2)
    for j, i in enumerate(idx):
        if not safe[i] or i < 3 or i + 3 >= len(q):
            continue
        anchor = np.searchsorted(norm, i)
        near = norm[max(0, anchor - 40) : anchor + 40]
        t = np.median(w[near], axis=0)
        sign = 1 if t[60] >= 0 else -1
        diff = sign * (w[i] - t)
        residual = diff[8:152].reshape(24, 6).mean(1)
        rate = np.median(rr[near])
        pre, late = rr[i] / rate, post[i] / rate
        before, after = rr[i - 1] / rate, post[i + 1] / rate
        var = np.median(abs(rr[near] / rate - 1))
        scatter = abs(before - 1) + abs(after - 1)
        span = width[i] / max(np.median(width[near]), 4)
        match = (abs(rr - rr[i]) < 0.075 * rate) & (abs(post - post[i]) < 0.13 * rate) & safe
        match[i] = False
        corr = long @ long[i]
        echo = match & (corr > 0.93)

        def best(mask):
            return corr[mask].max(initial=-1)

        def fit(a, b):
            return unit(w[i, a:b]) @ unit(t[a:b])

        data[j] = [
            width[i],
            span,
            np.sqrt(np.median(energy[near]) / energy[i]),
            amp[i] / np.median(amp[near]),
            fit(40, 81),
            slope[i] @ unit(np.diff(t[40:81])),
            fit(8, 40),
            fit(81, 150),
            np.std(diff[8:40]),
            np.std(diff[81:150]),
            noise[i],
            short[i + 1] @ unit(t[40:81]),
            short[i - 1] @ unit(t[40:81]),
            pre,
            late,
            pre + late,
            before,
            after,
            scatter,
            var,
            abs(pre + late - 2),
            *residual,
            echo.sum(),
            match.sum(),
            regular.sum(),
            best(v & match),
            best(other & (calls == 0) & match),
            (echo & v).sum(),
            (echo & other & (calls == 0)).sum(),
            v.sum() / len(q),
        ]
        ok[j] = True
    return data, ok
