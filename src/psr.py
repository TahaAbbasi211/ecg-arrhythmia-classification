"""Offline pre-QRS evidence on the fixed multiscale rescue timeline."""

import numpy as np
from scipy.ndimage import median_filter, maximum_filter1d
from scipy.signal import butter, sosfiltfilt
from src.msv_consensus import consensus
from src.msv_policy import repaired, strong
from src.rsn import normalize


def context(p):
    """Scale each RR by the surrounding rhythm, then measure local and global scatter."""
    data = np.zeros((len(p), 6))
    if len(p) < 25:
        return data.T
    rr = np.diff(p) / 360
    typical = median_filter(rr, size=25, mode="nearest")
    ratio = rr / typical
    scatter = median_filter(abs(ratio - 1), size=25, mode="nearest")
    data[2:-2] = np.stack([ratio[1:-2], ratio[2:-1], ratio[:-3], ratio[3:], scatter[1:-2], rr[1:-2]], 1)
    return data.T


def pre_qrs(signal, fs, p, anchors):
    """Use a robust patient template as a P-wave proxy. No P fiducials are assumed."""
    clean, veto = normalize(signal, fs)
    z = sosfiltfilt(butter(3, [2, 16], fs=fs, btype="bandpass", output="sos"), clean)
    i = np.rint(p * fs / 360).astype(int)
    offsets = np.arange(-round(0.25 * fs), -round(0.065 * fs))
    ok = (
        (i >= -offsets[0])
        & (i < len(z))
        & ~maximum_filter1d(veto, 2 * round(0.25 * fs) + 1)[i.clip(0, len(z) - 1)]
    )
    w = z[(i[:, None] + offsets).clip(0, len(z) - 1)]
    w -= w.mean(1, keepdims=True)
    norm = np.linalg.norm(w, axis=1)
    use = ok & anchors & (norm > 1e-6)
    valid = np.zeros(len(p), bool)
    corr, amp = np.zeros((2, len(p)))
    if use.sum() >= 30:
        unit = w / np.maximum(norm[:, None], 1e-6)
        template = np.median(unit[use], axis=0)
        length = np.linalg.norm(template)
        if length > 1e-6:
            valid = ok & (norm > 1e-6)
            corr[valid] = unit[valid] @ (template / length)
            amp[valid] = norm[valid] / np.median(norm[use])
    return dict(
        valid=valid,
        pcorr=corr,
        amp=amp,
        anchors=int(use.sum()),
        coherence=float(np.median(corr[use])) if use.any() else 0.0,
    )


def extract(signal, fs, a):
    grids, d = consensus(a)
    p, pred = grids["adaptive"]
    left, right, prior, following, noise, interval = context(p)
    out = dict(
        p=p,
        pred=pred,
        left=left,
        right=right,
        prior=prior,
        following=following,
        noise=noise,
        interval=interval,
        dense=d.get("dense", False),
    )
    q = a["q"]
    found = np.isin(p, q)
    ix = np.searchsorted(q, p[found])
    for k in (
        "height",
        "steep",
        "corr",
        "call",
        "ms",
        "mv",
        "pv",
        "high",
        "l",
        "r",
        "prev",
        "after",
        "mad",
        "rr",
    ):
        out[k] = np.zeros(len(p), bool if k == "high" else float)
    if len(q):
        features = {k: a[k] for k in ("height", "steep", "corr", "call", "ms", "mv", "pv")}
        features["high"] = strong(a)
        features.update(
            zip(("l", "r", "prev", "after", "mad", "rr"), repaired(a, 0.42, 21), strict=True)
        )
        for k, v in features.items():
            out[k][found] = v[ix]
    anchors = (
        out["high"]
        & (out["corr"] > 0.95)
        & (abs(left - 1) < 0.12)
        & (abs(right - 1) < 0.12)
        & (pred != 1)
        & (pred != 2)
    )
    out.update(pre_qrs(signal, fs, p, anchors))
    out["scatter"] = float(np.median(noise[2:-2])) if len(p) >= 25 else 0.0
    return out
