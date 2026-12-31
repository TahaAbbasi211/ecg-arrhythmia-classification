"""Low-amplitude QRS verification and single-pass expansion of local templates."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt
from src.arr import unit
from src.rsn import normalize

EXTRA = "snr displacement relative seeds coupling fraction seed_fit proto expanded peer_fit consensus".split()
BINS = 16


def detector(windows):
    """Locate the strongest 40 ms slope-energy peak against local flank noise."""
    diff = np.diff(windows, axis=1)
    energy = np.cumsum(np.column_stack((np.zeros(len(diff)), diff**2)), axis=1)
    # Windows span -200 through +200 ms at a common 250 Hz.
    power = (energy[:, 10:] - energy[:, :-10]) / 10
    pos = np.argmax(power[:, 35:56], axis=1) + 35
    signal = power[np.arange(len(pos)), pos]
    noise = np.median(power[:, np.r_[:20, 71:91]], axis=1)
    return np.sqrt(signal / np.maximum(noise, 1e-9)), abs(pos - 45) * 0.004


def expand(w, early, seeds, left, right, i):
    """Estimate an aligned QRS prototype from other premature complexes only."""
    ids = np.flatnonzero(early & (abs(left - left[i]) < 0.14) & (abs(right - right[i]) < 0.24))
    ids = ids[ids != i]
    if not len(ids):
        return np.zeros(8)
    v = seeds[ids]
    tight = abs(left[ids] - left[i]) < 0.05
    count = v.sum()
    fraction = (v.sum() + 1) / (len(v) + 2)
    # Align by up to 12 ms before testing for expansion.
    query = w[i, 3:-3]
    stack = np.stack([unit(w[ids, j : j + len(query)]) for j in range(7)], axis=1)
    similarity = stack @ unit(query)
    aligned = stack[np.arange(len(ids)), similarity.argmax(axis=1)]
    fit = similarity.max(axis=1)
    top = fit[v].max(initial=0)
    peers = fit.max(initial=0)
    summary = [count, (v & tight).sum(), fraction, top]
    if count < 2:
        return [*summary, 0, 0, peers, 0]
    best = np.flatnonzero(v)
    best = best[np.argsort(-fit[best], kind="stable")[:12]]
    center = unit(np.median(aligned[best], axis=0))
    # One bounded step. Never reuse a reclassification as a new seed.
    candidates = np.flatnonzero(~v & (fit > 0.87) & (aligned @ center > 0.81))
    extra = candidates[np.argsort(-fit[candidates], kind="stable")[: len(best)]]
    refined = unit(np.median(aligned[np.r_[best, extra]], axis=0))
    return [*summary, center @ unit(query), len(extra), peers, refined @ unit(query)]


def extract(signal, fs, b, peaks):
    n = len(peaks)
    q = b["q"]
    values = np.zeros((n, len(EXTRA)))
    shape = np.zeros((n, BINS * 2))
    keep = np.isin(peaks, q)
    ix = np.searchsorted(q, peaks[keep])
    if len(ix):
        if (np.diff(q) <= 0).any() or (np.diff(peaks) <= 0).any():
            raise ValueError("Invalid timeline")
        clean, veto = normalize(signal, fs)
        z = sosfiltfilt(butter(3, [3, 38], fs=fs, btype="bandpass", output="sos"), clean)
        samples = np.rint((q[:, None] / 360 + np.arange(-50, 51) / 250) * fs).astype(int)
        safe = b["safe"] & (samples[:, 0] >= 0) & (samples[:, -1] < len(z))
        safe &= ~veto[samples[:, 50].clip(0, len(z) - 1)]
        windows = z[samples.clip(0, len(z) - 1)]
        snr, offset = detector(windows)
        core = windows[:, 18:82]
        height = np.ptp(core[:, 12:53], axis=1)
        med = np.maximum(0.25, median_filter(b["pre"], size=31, mode="nearest"))
        left, right = b["pre"] / med, b["post"] / med
        quality = safe & (snr > 2) & (b["band1"] > 2.5) & (b["jitter"] < 0.075)
        normal = quality & (left > 0.85) & (left < 1.15) & (b["call"] == 0)
        normal[ix] = False
        early = quality & (left > 0.36) & (left < 0.88) & (right > 1.02) & (right < 1.65)
        seeds = early & (b["call"] == 2)
        if normal.sum() >= 25:
            reference = np.flatnonzero(normal)
            waves = unit(core)
            for row, i in zip(np.flatnonzero(keep), ix, strict=True):
                if not safe[i]:
                    continue
                j = np.searchsorted(reference, i)
                local = reference[max(0, j - 32) : j + 32]
                template = unit(np.median(waves[local], axis=0))
                scale = np.median(height[local])
                if scale < 1e-8:
                    continue
                values[row] = [
                    snr[i],
                    offset[i],
                    height[i] / scale,
                    *expand(core, early, seeds, left, right, i),
                ]
                sign = 1 if template[template.argmax()] >= -template.min() else -1
                bins = np.stack([waves[i], waves[i] - template]).reshape(2, BINS, -1).mean(axis=2)
                shape[row] = (sign * 2 * bins).ravel()
    return dict(zip(EXTRA, values.T, strict=True), shape=shape)
