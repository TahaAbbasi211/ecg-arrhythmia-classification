"""Multiscale QRS evidence and paired RR timing on the pre-rejection grid."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from src.arr import unit
from src.rsn import normalize, isolated
from src.mvr_scores import scores
from src.pim import encode
from src.pim_timing import guarded

BANDS = ((3, 16), (7, 32), (15, 42))


def scales(clean, fs, q):
    """Measure peak agreement at three bandwidths against local flanks."""
    center = np.rint(q * fs / 360).astype(int)
    offsets = np.arange(-round(0.18 * fs), round(0.18 * fs) + 1)
    window = (center[:, None] + offsets).clip(0, len(clean) - 1)
    inner = np.abs(offsets) <= 0.06 * fs
    outer = np.abs(offsets) >= 0.105 * fs
    result = {}
    positions = []
    for j, band in enumerate(BANDS):
        z = sosfiltfilt(butter(3, band, fs=fs, btype="bandpass", output="sos"), clean)
        a = z[window]
        core = a[:, inner]
        result[f"band{j}"] = np.sqrt((core**2).mean(1) / (1e-8 + (a[:, outer] ** 2).mean(1)))
        positions.append(offsets[inner][np.argmax(abs(core), axis=1)] / fs)
        if j == 1:
            shape = unit(a[:, np.abs(offsets) <= 0.09 * fs])
            result["steep"] = np.max(np.abs(np.diff(shape)), axis=1) * fs
            result["height"] = np.ptp(core, axis=1)
    result["jitter"] = np.ptp(positions, axis=0)
    return result, shape


def evidence(signal, fs, grid, a, cfg):
    (p, pred) = guarded(a, cfg)[0]["adaptive"]
    empty = dict(p=p, pred=pred, q=np.empty(0, int))
    if "q" not in grid or len(grid["q"]) < 32:
        return empty
    q = grid["q"]
    clean, veto = normalize(signal, fs)
    if q[0] < 0 or q[-1] >= len(clean) * 360 / fs or (np.diff(q) <= 0).any():
        raise ValueError("Invalid detection times")
    data, shape = scales(clean, fs, q)
    pos = np.rint(q * fs / 360).astype(int)
    safe = grid["safe"] & ~veto[pos.clip(0, len(veto) - 1)]
    calls = grid["calls"]
    diff = np.diff(q) / 360
    pre = np.r_[0, diff]
    post = np.r_[diff, 0]
    cycle = pre + post
    ratio = pre / np.maximum(cycle, 0.01)
    quality = safe & (data["band1"] > 3) & (data["jitter"] < 0.07)
    normal = quality & (calls == 0) & (ratio > 0.40) & (data["band1"] > 5)
    if normal.sum() < 25:
        return empty
    template = unit(np.median(shape[normal], axis=0))
    corr = shape @ template
    for name in ("height", "steep"):
        data[name] /= max(np.median(data[name][normal]), 1e-6)
    # Estimate coupling time from early recurring non-normal V proposals.
    seeds = quality & (calls == 2) & (pre > 0.28) & (ratio < 0.40) & (post > 0.55) & (corr < 0.82)
    center = np.median(pre[seeds]) if seeds.any() else 0
    mad = np.median(abs(pre[seeds] - center)) if seeds.any() else 0
    support = np.zeros(len(q), int)
    idx = np.flatnonzero(seeds)
    idx = idx[np.linspace(0, len(idx) - 1, min(len(idx), 256), dtype=int)]
    if len(idx):
        for start in range(0, len(q), 512):
            ii = np.arange(start, min(start + 512, len(q)))
            support[ii] = ((shape[ii] @ shape[idx].T > 0.93) & (ii[:, None] != idx)).sum(1)
    alternating = quality & (ratio < 0.4) & (pre > 0.28) & (post > 0.55)
    neighbors = np.zeros(len(q), int)
    for lag in (2, 4, 6, 8):
        match = alternating[lag:] & alternating[:-lag] & (abs(pre[lag:] - pre[:-lag]) < 0.075)
        neighbors[lag:] += match
        neighbors[:-lag] += match
    old = dict(zip(p, pred, strict=True))
    existing = np.array([old.get(t, -1) for t in q])
    available = isolated(q, p) | ((existing == 4) & isolated(q, grid["p"]))
    data.update(
        q=q,
        p=p,
        pred=pred,
        pre=pre,
        post=post,
        ratio=ratio,
        corr=corr,
        support=support,
        neighbors=neighbors,
        safe=safe,
        call=calls,
        existing=existing,
        available=available,
        seeds=int(seeds.sum()),
        center=float(center),
        mad=float(mad),
    )
    ii = np.searchsorted(q, a["q"])
    np.testing.assert_array_equal(q[ii], a["q"])
    x = a["x"]
    prob = scores(x, cfg["previous"])
    _, model = encode(x, cfg["model"])
    for name, values in dict(ms=prob["S"], mv=prob["V"], pv=model["V"]).items():
        col = np.zeros(len(q))
        col[ii] = values
        data[name] = col
    return data
