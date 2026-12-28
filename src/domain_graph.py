"""Two-lead prototypes computed from preceding predictions within one window."""

import numpy as np
from src.beat_graph import profile
from src.sv_clusters import normalize
from src.percentile_gat import COLUMNS, attention

METRICS = ("qrs", "pre", "timing", "mass", "spread", "nearest")
PROTOTYPES = tuple(f"{c}_{name}_proto" for c in "nsv" for name in METRICS)
FIELDS = COLUMNS + PROTOTYPES


def logits(x, model):
    if x.shape[1:] != (5, 5, len(FIELDS)) or not np.isfinite(x).all():
        raise ValueError("Invalid domain graph")
    h = np.clip((x - model["center"]) / model["scale"], -4, 4)
    if model["mode"] == "graph":
        h[..., len(COLUMNS) :] = 0
    for layer in model["layers"]:
        h = attention(h, layer)
    return h @ np.asarray(model["weight"]).T + model["bias"]


def scores(x, family):
    values = np.stack([logits(x, model) for model in family])
    margins = values[:, :, 1] - np.logaddexp(values[:, :, 0], values[:, :, 2])
    return margins.mean(0), margins.std(0), margins.min(0)


def refine(q, pre, rr, refine_steps=2):
    """Row zero is a query. Only other rows can contribute to the centroid."""
    if len(q) < 2:
        return (2.0, 2.0, 2.0, 0.0, 2.0, 2.0)
    shape = q[1:]
    phase = pre[1:]
    timing = rr[1:]
    dt = np.abs(timing - rr[0]).sum(1)
    distance = 1 - shape @ q[0] + 0.12 * (1 - phase @ pre[0]) + 0.8 * dt
    ids = np.argsort(distance, kind="stable")[:16]
    shape, phase, timing = shape[ids], phase[ids], timing[ids]
    base = np.exp(-5 * distance[ids])
    weights = base
    for step in range(refine_steps + 1):
        a = weights / weights.sum()
        template = normalize(a @ shape)
        wave = normalize(a @ phase)
        rhythm = a @ timing
        deviation = (
            1 - shape @ template + 0.12 * (1 - phase @ wave) + 0.8 * np.abs(timing - rhythm).sum(1)
        )
        if step < refine_steps:
            weights = base / (1 + (deviation / 0.15) ** 2)
    return (
        1 - template @ q[0],
        1 - wave @ pre[0],
        np.abs(rhythm - rr[0]).sum(),
        np.log1p(weights.sum()),
        a @ deviation,
        distance[ids[0]],
    )


def prototypes(signal, fs, p, prior, keep, idx, filter_fn):
    if (
        p.shape != prior.shape
        or keep.shape != p.shape
        or keep.dtype != bool
        or (np.diff(p) <= 0).any()
        or (np.diff(idx) <= 0).any()
        or (idx < 0).any()
        or (idx >= len(p)).any()
        or not keep[idx].all()
        or (prior[idx] != 2).any()
    ):
        raise ValueError("Invalid prototype timeline")
    out = np.empty((len(idx), len(PROTOTYPES)), np.float32)
    if not len(idx):
        return out
    pos = np.flatnonzero(keep)
    t = p[pos]
    b = prior[pos]
    q, _, _, pre, _ = profile(signal, fs, t, filter_fn)
    med = np.median(np.diff(t))
    d = np.diff(t, prepend=t[0] - med, append=t[-1] + med) / med
    rr = np.clip(np.column_stack((d[:-1], d[1:])), 0, 3)
    for j, i in enumerate(np.searchsorted(pos, idx)):
        local = np.arange(max(0, i - 300), min(len(pos), i + 301))
        local = local[local != i]
        for c in range(3):
            selected = np.r_[i, local[b[local] == c]]
            out[j, c * len(METRICS) : (c + 1) * len(METRICS)] = refine(
                q[selected], pre[selected], rr[selected]
            )
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite prototypes")
    return out


def attach(x, proto):
    if x.shape != (len(proto), 5, 5, len(COLUMNS)) or proto.shape != (len(x), len(PROTOTYPES)):
        raise ValueError("Prototype grid mismatch")
    # Condition messages on the target's patient-specific prototypes.
    return np.concatenate(
        [x, np.broadcast_to(proto[:, None, None, :], (*x.shape[:-1], len(PROTOTYPES)))], axis=-1
    )
