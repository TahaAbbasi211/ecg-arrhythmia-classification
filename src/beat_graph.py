"""Record-local QRS tracking and directed, two-hop ECG neighbourhoods."""

import numpy as np
from src import portable, pipeline
from src.sv_clusters import cluster, normalize
from src.pt_timing import morphology

FIELDS = (
    "coupling",
    "pause",
    "sum_rr",
    "rr_seconds",
    "local_rr",
    "irregularity",
    "n",
    "s",
    "v",
    "s_local",
    "v_local",
    "s_rate",
    "v_rate",
    "width",
    "amplitude",
    "normal_error",
    "previous_error",
    "next_error",
    "return_error",
    "mass",
    "distance",
    "spread",
    "cluster_n",
    "cluster_s",
    "cluster_v",
    "cluster_rr",
    "cluster_pause",
    "since",
    "until",
    "previous_match",
    "next_match",
    "pre_energy",
    "s_pre",
    "n_pre",
    "s_timing",
    "s_support",
    "s_qrs",
    "v_support",
)


def eligible(p, base, prior, keep):
    if (
        p.ndim != 1
        or not np.issubdtype(p.dtype, np.integer)
        or (np.diff(p) <= 0).any()
        or keep.dtype != bool
        or any(v.shape != p.shape for v in (base, prior, keep))
    ):
        raise ValueError("Invalid timeline")
    if len(p) < 80 or (keep & (base == 1)).sum() < 10 or (keep & (base == 0)).sum() < 40:
        return np.empty(0, int)
    rr = np.diff(p, prepend=p[0])
    med = np.median(rr[1:])
    ok = keep & (base == 2) & (prior == 2) & np.roll(keep, 1) & np.roll(keep, -1)
    ok[:3] = ok[-3:] = False
    ok &= (
        (rr >= 106) & (rr < 0.88 * med) & (np.roll(rr, -1) > 0.75 * med) & (np.roll(rr, -1) < 1.8 * med)
    )
    return np.flatnonzero(ok)


def edges(labels):
    """Self loops at boundaries. Four directed edges follow time and QRS recurrence."""
    n = len(labels)
    i = np.arange(n)
    links = np.column_stack([i, np.maximum(i - 1, 0), np.minimum(i + 1, n - 1), i, i])
    for g in np.unique(labels):
        ids = np.flatnonzero(labels == g)
        links[ids[1:], 3] = ids[:-1]
        links[ids[:-1], 4] = ids[1:]
    return links


def profile(signal, fs, p, filter_fn):
    signal = np.asarray(signal, float)
    if signal.ndim != 2 or signal.shape[1] != 2:
        raise ValueError("Expected synchronized leads")
    sos, _ = pipeline._load_sos()
    z = np.column_stack(
        [filter_fn(sos, portable.to_360hz(portable.sanitize_signal(s, fs), fs)) for s in signal.T]
    )
    if p[0] < 82 or p[-1] + 36 >= len(z):
        raise ValueError("Insufficient beat context")
    beats = z[p[:, None] + np.arange(-30, 37)]
    slope, width = morphology(beats)
    centered = beats - beats[:, :6].mean(1, keepdims=True)
    amplitude = np.linalg.norm(np.ptp(beats, axis=1), axis=1)
    shape = normalize(centered[:, ::2].reshape(len(p), -1))
    q = normalize(np.column_stack((shape, slope)))
    w = z[p[:, None] + np.arange(-82, -23, 2)]
    w -= np.linspace(0, 1, w.shape[1])[None, :, None] * (w[:, -1:] - w[:, :1]) + w[:, :1]
    pre = w.reshape(len(w), -1)
    return q, width, amplitude, normalize(pre), np.linalg.norm(pre, axis=1)


def window_mean(v, span=60):
    i = np.arange(len(v))
    left = np.maximum(i - span, 0)
    right = np.minimum(i + span + 1, len(v))
    sums = np.r_[0, np.cumsum(v)]
    return (sums[right] - sums[left]) / (right - left)


def recurrence(q, labels, base, rr, pause):
    z = np.zeros((len(q), 8))
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        centre = normalize(q[ids].mean(0))
        dist = 1 - q[ids] @ centre
        z[ids, 0] = len(ids) / len(q)
        z[ids, 1] = dist
        z[ids, 2] = np.median(dist)
        z[ids, 3:6] = [(base[ids] == k).mean() for k in range(3)]
        z[ids, 6:] = np.median(rr[ids]), np.median(pause[ids])
    return z


def graph(signal, fs, p, base, prior, keep, filter_fn=portable.filtfilt):
    """Return original query indices, two-hop node features and local cluster IDs."""
    idx = eligible(p, base, prior, keep)
    if not len(idx):
        return idx, np.empty((0, 5, 5, len(FIELDS)), np.float32), np.empty(0, int)
    pos = np.flatnonzero(keep)
    t = p[pos]
    b = base[pos]
    query = np.searchsorted(pos, idx)
    q, width, amp, pre, energy = profile(signal, fs, t, filter_fn)
    labels = cluster(q, cap=10)
    link = edges(labels)
    _, prev, nxt, earlier, later = link.T
    normal = b == 0
    templ = normalize(np.median(q[normal], axis=0))
    scale = max(1e-6, np.median(amp[normal]))
    med = np.median(np.diff(t))
    rr = np.diff(t, prepend=t[0] - med) / med
    pause = rr[nxt]

    def dist(j):
        return 1 - np.sum(q * q[j], 1)

    stats = recurrence(q, labels, b, rr, pause)
    n, s, v = [b == k for k in range(3)]
    nodes = np.column_stack(
        (
            rr,
            pause,
            rr + pause,
            rr * med / 360,
            window_mean(rr),
            window_mean(abs(rr - 1)),
            n,
            s,
            v,
            window_mean(s),
            window_mean(v),
            np.full(len(b), s.mean()),
            np.full(len(b), v.mean()),
            width / np.median(width[n]),
            amp / scale,
            1 - q @ templ,
            dist(prev),
            dist(nxt),
            1 - np.sum(q[prev] * q[nxt], 1),
            stats,
            np.log1p((t - t[earlier]) / med),
            np.log1p((t[later] - t) / med),
            dist(earlier),
            dist(later),
            energy / scale,
            1 - pre @ normalize(np.median(pre[s], axis=0)),
            1 - pre @ normalize(np.median(pre[n], axis=0)),
            np.zeros((len(b), 4)),
        )
    )
    hops = link[link[query]]
    for i in np.unique(hops):
        local = np.arange(max(0, i - 240), min(i + 241, len(b)))
        local = local[local != i]
        timing = abs(rr[local] - rr[i]) + abs(pause[local] - pause[i])
        match = 1 - q[local] @ q[i]
        support = (timing < 0.16) & (match < 0.20)
        sd = timing[s[local]]
        sq = (match + 0.5 * timing)[s[local]]
        nodes[i, -4:] = [
            np.sort(sd)[:3].mean() if len(sd) else 2,
            np.log1p((support & s[local]).sum()),
            np.sort(sq)[:3].mean() if len(sq) else 2,
            np.log1p((support & v[local]).sum()),
        ]
    if nodes.shape[1] != len(FIELDS) or not np.isfinite(nodes).all():
        raise ValueError("Invalid node features")
    return idx, nodes[hops].astype(np.float32), labels[query]
