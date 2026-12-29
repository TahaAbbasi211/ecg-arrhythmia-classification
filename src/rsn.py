"""Research-only offline rescue of collapsed single-channel ECG timelines."""

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d, median_filter
from scipy.signal import butter, sosfiltfilt


def normalize(signal, fs):
    """Bound impulse influence before estimating drift and robust QRS scale."""
    x = np.asarray(signal, float)
    if (
        x.ndim != 1
        or not np.isfinite(x).all()
        or not np.isfinite(fs)
        or not 100 <= fs <= 2000
        or len(x) < 10 * fs
    ):
        raise ValueError("Expected at least ten seconds of finite single-lead ECG at 100–2000 Hz")
    lo, mid, hi = np.quantile(x, [0.02, 0.5, 0.98])
    width = hi - lo
    if width <= 0:
        return np.zeros_like(x), np.ones(len(x), bool)
    z = (x - mid) / width
    bad = np.abs(z) > 4
    # Mask discontinuities as well as over-range samples. Dilate before filtering
    # so that the shoulders of an impulse do not set the initial detector gain.
    bad[1:] |= np.abs(np.diff(z)) > 1
    bridge = maximum_filter1d(bad, 2 * round(0.06 * fs) + 1)
    if bridge.all():
        return np.zeros_like(x), bridge
    if bridge.any():
        good = np.flatnonzero(~bridge)
        z[bridge] = np.interp(np.flatnonzero(bridge), good, z[good])
    z -= uniform_filter1d(z, round(0.65 * fs), mode="nearest")
    # Smooth bounded gain reduces the leverage of isolated high-energy complexes.
    clean = 1.5 * np.tanh(z / 1.5)
    veto = maximum_filter1d(bad, 2 * round(0.25 * fs) + 1)
    return clean, veto


def eligible(n_peaks, n_samples, fs, veto):
    return n_peaks * 60 * fs < 10 * n_samples and veto.any() and not veto.all()


def verify(clean, veto, fs, peaks):
    """Measure concentration, background contrast and local morphology at 360 Hz peaks."""
    p = np.rint(np.asarray(peaks) * fs / 360).astype(int)
    core = sosfiltfilt(butter(3, [8, 32], fs=fs, btype="bandpass", output="sos"), clean)
    broad = sosfiltfilt(butter(3, [3, 40], fs=fs, btype="bandpass", output="sos"), clean)
    offsets = np.arange(-round(0.2 * fs), round(0.2 * fs) + 1)
    windows = (p[:, None] + offsets).clip(0, len(clean) - 1)
    inner = np.abs(offsets) <= 0.06 * fs
    outer = np.abs(offsets) >= 0.1 * fs
    x = core[windows]
    energy = x[:, inner] ** 2
    contrast = np.sqrt(energy.mean(1) / (1e-8 + (x[:, outer] ** 2).mean(1)))
    concentration = energy.sum(1) / (1e-8 + (broad[windows] ** 2).sum(1))
    peak = np.max(np.abs(x[:, inner]), axis=1)
    shape = x[:, ~outer]
    shape /= np.maximum(np.linalg.norm(shape, axis=1, keepdims=True), 1e-8)
    safe = (~veto[p]) & (p >= -offsets[0]) & (p + offsets[-1] < len(clean))
    votes = np.zeros(len(p), int)
    for lag in range(1, min(9, len(p))):
        similar = (
            ((shape[lag:] * shape[:-lag]).sum(1) >= 0.90)
            & safe[lag:]
            & safe[:-lag]
            & (p[lag:] - p[:-lag] <= fs * 12)
        )
        votes[lag:] += similar
        votes[:-lag] += similar
    return dict(safe=safe, contrast=contrast, concentration=concentration, amplitude=peak, votes=votes)


def isolated(q, p):
    """Prevent any new event sharing a possible reference with a prior event at ±150 ms."""
    if not len(p):
        return np.ones(len(q), bool)
    i = np.searchsorted(p, q)
    return (np.abs(q - p[np.maximum(0, i - 1)]) > 108) & (np.abs(q - p[np.minimum(len(p) - 1, i)]) > 108)


def rhythm(q, calls):
    """Only estimate intervals on verified complexes. Abstain across gaps."""
    if len(q) < 21:
        return np.zeros(len(q), bool)
    delta = np.diff(q)
    typical = median_filter(delta, size=21, mode="nearest")
    left = delta[:-1] / typical[:-1]
    right = delta[1:] / typical[:-1]
    accepted = (calls[1:-1] == 1) & (left < 0.75) & (right >= 0.95) & (left + right <= 2)
    valid = (delta[:-1] >= 90) & (delta[1:] <= 540) & (typical[:-1] <= 450)
    return np.r_[False, valid & accepted, False]


def artifact_clusters(p, pred, veto):
    """Drop only components containing exclusively vetoed unresolved calls."""
    if not len(p):
        return np.zeros(0, bool)
    component = np.cumsum(np.r_[False, np.diff(p) > 108])
    protected = np.bincount(component, weights=(pred != 4) | ~veto)
    return protected[component] == 0


def timelines(a):
    """Return original, normalized, verified and selective timelines. X denotes unresolved."""
    p, pred = a["p"], a["pred"]
    original = p, pred
    result = dict(
        original=original, normalized=original, verified=original, selective=original, targeted=original
    )
    if "q" not in a:
        return result
    q, calls = a["q"], a["calls"]
    result["normalized"] = q, calls
    ok = (
        a["safe"]
        & (a["contrast"] >= 3)
        & (a["concentration"] >= 0.30)
        & (a["votes"] >= 5)
        & (a["amplitude"] >= 0.08)
    )
    q, calls = q[ok], calls[ok]
    selected = rhythm(q, calls)
    add = isolated(q, p)
    drop = artifact_clusters(p, pred, a["old_veto"])
    strong = (a["contrast"][ok] >= 5) & (a["votes"][ok] >= 10) & (a["concentration"][ok] >= 0.4)
    for key, take in (
        ("verified", add),
        ("selective", add & (strong | selected)),
        ("targeted", add & selected),
    ):
        new = calls if key == "verified" else np.where(selected, 1, 4)
        merged = np.r_[p[~drop], q[take]]
        order = np.argsort(merged)
        result[key] = merged[order], np.r_[pred[~drop], new[take]][order]
    return result
