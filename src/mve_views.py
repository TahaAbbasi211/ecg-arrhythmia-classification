"""Generate residual V candidates and local two-lead waveform comparisons."""

import numpy as np
from scipy.ndimage import median_filter
from src import portable, pipeline
from src.sv_clusters import normalize
from src.pbd import infer
from src.pbd_guard import guarded


def candidates(p, keep, prior, retained):
    if (
        p.ndim != 1
        or not np.issubdtype(p.dtype, np.integer)
        or (np.diff(p) <= 0).any()
        or keep.dtype != bool
        or keep.shape != p.shape
        or prior.shape != p.shape
    ):
        raise ValueError("Invalid timeline")
    ids = np.flatnonzero(keep)
    if len(ids) < 4:
        return retained.copy()
    rr = np.diff(p[ids])
    local = median_filter(rr, size=41, mode="nearest")
    scale = np.clip(local, 0.65 * np.median(rr), 1.45 * np.median(rr))
    short = rr[:-1] / scale[:-1]
    pause = rr[1:] / scale[:-1]
    # Permit short runs and atypical pauses excluded by the older global mask.
    take = (rr[:-1] >= 90) & (rr[1:] >= 70) & ((short < 0.95) | ((short < 1.05) & (pause > 1.15)))
    new = ids[1:-1][take & (prior[ids[1:-1]] == 2)]
    return np.union1d(retained, new)


def segment(z, p, start, end, step):
    grid = z[np.clip(p[:, None] + np.arange(start, end, step), 0, len(z) - 1)]
    grid -= grid[:, :1] + (grid[:, -1:] - grid[:, :1]) * np.linspace(0, 1, grid.shape[1])[None, :, None]
    return grid


def compare(shape, codes, index):
    # Exclude the anchor from every neighbourhood, including the V comparison.
    out = []
    for lo in range(0, len(index), 128):
        ii = index[lo : lo + 128]
        dist = np.maximum(0, 1 - shape[ii] @ shape.T)
        dist[np.arange(len(ii)), ii] = np.inf
        row = []
        for c in range(3):
            values = dist[:, codes == c]
            # Pad absent or small classes with a conservative distance.
            best = np.partition(np.pad(values, ((0, 0), (0, 3)), constant_values=2.0), 2, axis=1)[:, :3]
            row.extend([best.min(1), best.mean(1)])
        k = min(12, len(codes) - 1)
        near = np.argpartition(dist, k - 1, axis=1)[:, :k]
        weight = np.exp(-np.take_along_axis(dist, near, axis=1) / 0.08)
        for c in range(3):
            row.append((weight * (codes[near] == c)).sum(1) / (0.1 + weight.sum(1)))
        out.append(np.column_stack(row))
    return np.vstack(out)


def views(signal, fs, p, keep, prior, idx, filter_fn):
    if not len(idx):
        return np.empty((0, 65))
    if (
        signal.ndim != 2
        or signal.shape[1] != 2
        or not np.isfinite(signal).all()
        or len(p) < 4
        or keep.sum() < 2
        or not keep[idx].all()
        or (prior[idx] != 2).any()
    ):
        raise ValueError("Invalid ECG or candidate")
    sos, _ = pipeline._load_sos()
    z = np.column_stack(
        [filter_fn(sos, portable.to_360hz(portable.sanitize_signal(s, fs), fs)) for s in signal.T]
    )
    ids = np.flatnonzero(keep)
    codes = prior[ids]
    t = p[ids]
    if t[-1] >= len(z) or t[0] < 0:
        raise ValueError("Signal length mismatch")
    j = np.searchsorted(ids, idx)
    typical = np.median(np.diff(t))
    rr = np.diff(t, prepend=t[0] - typical, append=t[-1] + typical)
    med = median_filter(rr, 41, mode="nearest")
    pair = np.column_stack((rr[:-1] / med[:-1], rr[1:] / med[:-1]))
    a, b = pair[j].T
    values = [a, b, a + b, rr[j] / typical, rr[j + 1] / typical, med[j] / 360]
    for span in (12, 100):
        left, right = np.maximum(j - span, 0), np.minimum(j + span + 1, len(t))
        for c in range(3):
            count = np.r_[0, np.cumsum(codes == c)]
            values.append((count[right] - count[left] - (c == 2)) / (right - left - 1))
    pieces = [np.column_stack(values)]
    shapes = []
    for start, end, step in ((-92, -24, 2), (-28, 37, 1), (36, 120, 2)):
        w = segment(z, t, start, end, step)
        amplitude = np.maximum(np.ptp(w, axis=1), 1e-6)
        ratio = amplitude[j] / np.maximum(np.median(amplitude, axis=0), 1e-5)
        slopes = np.diff(w, axis=1)
        sharp = np.max(np.abs(slopes), axis=1) / amplitude
        shape = normalize(
            np.column_stack((normalize(w.reshape(len(t), -1)), normalize(slopes.reshape(len(t), -1))))
        )
        shapes.append(shape)
        pieces.extend([np.column_stack((np.log(ratio), sharp[j])), compare(shape, codes, j)])
    # Joint neighbours use morphology and local coupling/return intervals.
    timing = np.exp(-(((pair[:, :, None] - np.linspace(0.4, 1.6, 13)) / 0.13) ** 2))
    fused = normalize(np.column_stack((*shapes, normalize(timing.reshape(len(t), -1)))))
    pieces.append(compare(fused, codes, j))
    pieces.append(
        np.column_stack(
            [np.sum(s[j] * s[np.maximum(0, j - 1)], axis=1) for s in shapes]
            + [np.mean(codes == c) * np.ones(len(j)) for c in (1, 2)]
        )
    )
    return np.column_stack(pieces)


def prepare(a, name, model, loader, filter_fn):
    q, r, h = infer(a, name, model)
    prior, route = guarded(a, q, r, h, model["limit"])
    old = a["idx"][route == 0]
    p, keep = a["p"], a["keep"]
    idx = candidates(p, keep, prior, old)
    prob = np.full(len(idx), -1.0)
    prob[np.searchsorted(idx, old)] = q[route == 0]
    signal, fs = loader() if len(idx) else (None, None)
    x = views(signal, fs, p, keep, prior, idx, filter_fn)
    return dict(prior=prior, idx=idx, x=x, prob=prob)
