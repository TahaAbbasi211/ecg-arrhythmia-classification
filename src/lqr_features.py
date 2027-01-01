"""Second-pass low-gain proposals and amplitude-independent QRS descriptors."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import median_filter, uniform_filter1d
from src.arr import unit
from src.avd_features import FIELDS as PRIOR

FIELDS = (
    "type logit extra gain slope width focus noise early late cycle variation "
    "local_v local_n v_count v_pre n_pre v_support n_support density "
    "v_fit n_fit tail_fit amp_ratio pre post left_amp right_amp "
    "left_type right_type v_rate v_fraction"
).split()


def search(z, fs, p):
    # Broader energy window than AVD, with a lower patient-relative floor.
    energy = uniform_filter1d(np.gradient(z) ** 2, max(3, round(fs * 0.104)))
    level = energy[np.rint(p * fs / 360).astype(int).clip(0, len(z) - 1)]
    peaks = find_peaks(energy, distance=round(0.32 * fs))[0]
    t = np.rint(peaks * 360 / fs).astype(int)
    i = np.searchsorted(p, t).clip(1, len(p) - 1)
    floor = median_filter(level, size=41, mode="nearest")[i] * 0.002
    ok = (t - p[i - 1] > 108) & (p[i] - t > 108) & (energy[peaks] > np.maximum(floor, 1e-14))
    return t[ok]


def shapes(z, fs, t):
    # Center on the strongest excursion after subtracting the endpoint trend.
    idx = np.rint((t[:, None] / 360 + np.arange(-60, 61) / 250) * fs).astype(int)
    w = z[idx.clip(0, len(z) - 1)]
    w -= np.linspace(w[:, :10].mean(1), w[:, -10:].mean(1), 121).T
    center = abs(w[:, 44:77]).argmax(1) + 44
    y = w[np.arange(len(t))[:, None], center[:, None] + np.arange(-40, 41)]
    core = y[:, 14:67]
    diff = np.diff(core)
    amp = np.ptp(core, axis=1).clip(1e-9)
    slope = abs(diff).max(1)
    power = (diff**2).cumsum(1)
    focus = power[:, -1] / (np.diff(y) ** 2).sum(1).clip(1e-16)
    power /= power[:, -1:].copy().clip(1e-16)
    width = 4 * ((power < 0.95).sum(1) - (power < 0.05).sum(1))
    noise = np.median(abs(np.diff(y)[:, np.r_[0:12, 68:80]]), axis=1) / amp
    desc = np.column_stack([unit(y[:, ::2]) * np.sqrt(0.7), unit(np.diff(core[:, ::2])) * np.sqrt(0.3)])
    return desc.astype(np.float32), amp, slope, width, focus, noise


def extract(signal, fs, grid, peaks, x, info):
    p, q = grid
    if (
        p.ndim != 1
        or p.shape != q.shape
        or (np.diff(p) <= 0).any()
        or not np.isfinite(p).all()
        or not np.isfinite(fs)
        or fs < 100
        or np.ndim(signal) != 1
        or not np.isfinite(signal).all()
        or x.shape != (len(peaks), len(PRIOR))
        or not np.isfinite(x).all()
        or not np.isin(q, [0, 1, 2, 3, 4, 6]).all()
    ):
        raise ValueError("Invalid signal or AVD inputs")
    empty = (np.empty(0, int), np.empty((0, len(FIELDS)), np.float32), np.empty((0, 67), np.float32))
    if len(p) < 50 or len(signal) < fs * 5:
        return empty
    if p[0] < 0 or p[-1] * fs / 360 >= len(signal) + 1:
        raise ValueError("Invalid timeline")
    z = sosfiltfilt(butter(3, [2, 34], fs=fs, btype="bandpass", output="sos"), signal)
    prior = dict(zip(PRIOR, x.T, strict=True))
    typ = prior["type"]
    score = info["score"]
    i = np.searchsorted(p, peaks).clip(1, len(p) - 1)
    clear = (peaks - p[i - 1] > 108) & (p[i] - peaks > 108)
    # Keep predicted V for building the training library only. Never undo a suppression.
    keep = ~info["active"] & (
        (typ == 2) | ((typ != 5) & (score > -0.5)) | ((typ == 5) & clear & (score > -2))
    )
    base = peaks[keep]
    new = search(z, fs, p)
    old = np.sort(peaks[keep & (typ == 5)])
    if len(old):
        j = np.searchsorted(old, new)
        new = new[(abs(new - old[j.clip(0, len(old) - 1)]) > 108) & (abs(new - old[j - 1]) > 108)]
    t = np.r_[base, new]
    if not len(t):
        return empty
    kind = np.r_[typ[keep], np.full(len(new), 5, int)]
    added = kind == 5
    i = np.searchsorted(p, t)
    if not np.array_equal(p[i[~added]], t[~added]) or not np.array_equal(q[i[~added]], kind[~added]):
        raise ValueError("Misaligned AVD labels")
    left = (i - 1).clip(0, len(p) - 1)
    right = (i + ~added).clip(0, len(p) - 1)
    pre, post = (t - p[left]) / 360, (p[right] - t) / 360
    rr = np.diff(p, prepend=p[0]) / 360
    med = median_filter(rr, size=41, mode="nearest").clip(0.3, 1.9)
    variation = median_filter(abs(rr - med), size=41, mode="nearest")[left] / med[left]
    d, amp, slope, width, focus, noise = shapes(z, fs, np.r_[p, t])
    a = slice(len(p), None)

    def ratio(v):
        return v[a] / median_filter(v[: len(p)], size=51, mode="nearest")[left].clip(1e-8)

    def match(c):
        ids = np.flatnonzero(q == c)
        if not len(ids):
            return np.zeros((3, len(t)))
        ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), 256), dtype=int)]
        corr = d[a] @ d[ids].T
        corr[abs(t[:, None] - p[ids]) <= 720] = -1
        best = ids[corr.argmax(1)]
        return corr.max(1), abs(rr[best] - pre), (corr > 0.92).sum(1)

    v, vpre, vs = match(2)
    n, npre, ns = match(0)

    def extend(k):
        return np.r_[prior[k][keep], np.zeros(len(new))]

    values = np.column_stack(
        [
            kind,
            np.r_[score[keep], np.zeros(len(new))],
            np.arange(len(t)) >= len(base),
            ratio(amp),
            ratio(slope),
            width[a],
            focus[a],
            noise[a],
            pre / med[left],
            post / med[left],
            (pre + post) / med[left],
            variation,
            v,
            n,
            np.full(len(t), (q == 2).sum()),
            vpre,
            npre,
            vs,
            ns,
            uniform_filter1d((q == 2).astype(float), 51)[left],
            extend("v_fit"),
            extend("n_fit"),
            extend("tail_fit"),
            extend("amp_ratio"),
            pre,
            post,
            amp[left] / amp[a],
            amp[right] / amp[a],
            q[left],
            q[right],
            extend("v_rate"),
            extend("v_fraction"),
        ]
    )
    ok = (amp[a] > 1e-5) & (pre > 0.16) & (post > 0.16)
    ok &= (np.arange(len(t)) < len(base)) | (
        (pre < 0.92 * med[left]) & (post > 1.05 * med[left]) & (focus[a] > 0.65)
    )
    return t[ok], values[ok].astype(np.float32), d[a][ok]
