"""Local class distances from frozen ECG embeddings and preceding predictions."""

import numpy as np
from src.domain_graph import FIELDS as BASE
from src.ecg_encoder import encode, filtered, patches

METRICS = ("nearest", "top3", "qrs", "pre", "timing", "count", "best_qrs", "best_pre")
COLUMNS = BASE + tuple(f"{c}_ssl_{k}" for c in "nsv" for k in METRICS)
DIM = 128


def features(signal, fs, p, keep, prior, idx, x, model, filter_fn):
    if (
        p.shape != prior.shape
        or keep.shape != p.shape
        or keep.dtype != bool
        or (np.diff(idx) <= 0).any()
        or (idx < 0).any()
        or (idx >= len(p)).any()
        or not keep[idx].all()
        or (prior[idx] != 2).any()
        or x.shape != (len(idx), len(BASE))
    ):
        raise ValueError("Invalid encoder grid")
    if not len(idx):
        return np.empty((0, len(COLUMNS) + DIM), np.float32)
    pos = np.flatnonzero(keep)
    t = p[pos]
    b = prior[pos]
    w = patches(filtered(signal, fs, filter_fn), t)
    z = encode(w, model)
    med = np.median(np.diff(t))
    d = np.diff(t, prepend=t[0] - med, append=t[-1] + med) / med
    rr = np.clip(np.column_stack((d[:-1], d[1:])), 0, 3)
    query = np.searchsorted(pos, idx)
    out = np.empty((len(idx), 3, len(METRICS)), np.float32)
    for j, i in enumerate(query):
        ids = np.arange(max(0, i - 480), min(len(pos), i + 481))
        ids = ids[ids != i]
        q, pre = np.maximum(0, 1 - (z[ids] * z[i]).sum(-1).mean(1)).T
        dt = np.abs(rr[ids] - rr[i]).sum(1)
        dist = q + 0.25 * pre + 0.8 * dt
        for c in range(3):
            use = np.flatnonzero(b[ids] == c)
            if not len(use):
                out[j, c] = (3, 3, 2, 2, 3, 0, 2, 2)
                continue
            best = use[np.argsort(dist[use], kind="stable")[:3]]
            out[j, c] = (
                dist[best[0]],
                dist[best].mean(),
                q[best].mean(),
                pre[best].mean(),
                dt[best].mean(),
                np.log1p((dist[use] < 0.35).sum()),
                q[use].min(),
                pre[use].min(),
            )
    result = np.column_stack((x, out.reshape(len(idx), -1), z[query].reshape(len(idx), DIM)))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite ECG representation")
    return result.astype("f")
