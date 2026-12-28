"""Offline patient-relative RR and width ranks with two-hop graph attention."""

import numpy as np
from src.beat_graph import FIELDS
from src.graph_scores import design

RANKS = ("n_early", "s_early", "n_pause", "s_pause", "width_rank", "shape_rank")
COLUMNS = FIELDS + RANKS


def percentile(reference, values):
    """Empirical midrank. The reference distribution is local to one window."""
    a = np.sort(np.asarray(reference, float))
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or not np.isfinite(values).all():
        raise ValueError("Invalid percentile inputs")
    return (np.searchsorted(a, values, "left") + np.searchsorted(a, values, "right")) / (2 * len(a))


def augment(p, base, keep, x):
    design(x, "graph")
    if (
        keep.dtype != bool
        or p.ndim != 1
        or p.shape != base.shape
        or p.shape != keep.shape
        or (np.diff(p) <= 0).any()
    ):
        raise ValueError("Invalid peak grid")
    if not len(x):
        return np.empty((0, 5, 5, len(COLUMNS)), np.float32)
    t = p[keep]
    b = base[keep][1:-1]
    rr = np.diff(t)
    rr = (rr / np.median(rr)).astype(np.float32)
    f = dict(zip(FIELDS, np.moveaxis(x, -1, 0), strict=True))
    ranks = []
    for ref, query in [(rr[:-1], "coupling"), (rr[1:], "pause")]:
        for label in (0, 1):
            ranks.append(percentile(ref[b == label], f[query]))
    # These are conditional reference distributions. Each neighbouring
    # position contributes once per candidate, including recurrent links.
    near = x[:, 1:, 0, :].reshape(-1, len(FIELDS))
    anchors = near[near[:, FIELDS.index("n")] == 1]
    if len(anchors) < 5:
        anchors = near
    for name in ("width", "normal_error"):
        ranks.append(percentile(anchors[:, FIELDS.index(name)], f[name]))
    return np.concatenate([x, np.stack(ranks, axis=-1).astype(np.float32)], axis=-1)


def attention(h, layer, uniform=False):
    """Directed GATv2 style attention with a learned embedding per edge type."""
    q = h[..., 0:1, :] @ np.asarray(layer["q"]).T
    k = h @ np.asarray(layer["k"]).T + layer["relation"]
    scores = np.tanh(q + k) @ np.asarray(layer["axis"])
    if uniform:
        scores.fill(0)
    a = np.exp(scores - scores.max(axis=-1, keepdims=True))
    a /= a.sum(axis=-1, keepdims=True)
    return np.tanh(q[..., 0, :] + (a[..., None] * k).sum(-2) + layer["bias"])


def logits(x, model, uniform=False):
    if x.ndim != 4 or x.shape[1:] != (5, 5, len(COLUMNS)) or not np.isfinite(x).all():
        raise ValueError("Invalid attention features")
    h = np.clip((x - model["center"]) / model["scale"], -4, 4)
    for layer in model["layers"]:
        h = attention(h, layer, uniform)
    return h @ np.asarray(model["weight"]).T + model["bias"]


def evidence(x, models, uniform=False):
    values = np.stack([logits(x, model, uniform) for model in models])
    odds = values[:, :, 1] - np.logaddexp(values[:, :, 0], values[:, :, 2])
    return odds.mean(0), odds.std(0), odds.min(0)
