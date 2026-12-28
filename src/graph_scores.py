"""NumPy inference on directed temporal and recurrent QRS edges."""

import numpy as np
from src.beat_graph import FIELDS


def design(x, mode):
    if x.ndim != 4 or x.shape[1:] != (5, 5, len(FIELDS)) or not np.isfinite(x).all():
        raise ValueError("Invalid graph batch")
    # Keep the query's features identical in the three models.
    count = {"node": 1, "temporal": 3, "graph": 5}[mode]
    return x[:, :count, :count]


def logits(x, params):
    h = design(x, params["mode"])
    h = np.clip((h - np.asarray(params["center"])) / np.asarray(params["scale"]), -4, 4)
    for i, layer in enumerate(params["layers"]):
        if i < 2:
            h = h.reshape(*h.shape[:-2], h.shape[-2] * h.shape[-1])
        h = h @ np.asarray(layer["w"]).T + layer["b"]
        if i < 2:
            h = np.tanh(h)
    return h


def margin(x, models):
    scores = []
    for model in models:
        a = logits(x, model)
        scores.append(a[:, 1] - np.logaddexp(a[:, 0], a[:, 2]))
    values = np.stack(scores)
    return values.mean(0) - values.std(0)


def masks(x):
    f = dict(zip(FIELDS, x[:, 0, 0].T, strict=True))
    # Require consistent early timing, preserved width and sufficient S support.
    # Keep the previous short-interval guard when S predictions are frequent.
    eligible = (
        (f["s_local"] >= 0.04)
        & (f["v_local"] < 0.15)
        & (f["width"] >= 0.90)
        & (f["width"] <= 1.20)
        & (f["coupling"] < 0.72)
        & (f["pause"] > 1.10)
        & (f["sum_rr"] < 2.10)
        & (f["s_rate"] > 0.02)
        & (f["v_rate"] < 0.10)
        & (f["cluster_s"] > 0.01)
        & ((f["s_rate"] < 0.10) | (f["rr_seconds"] <= 0.45))
    )
    close = (f["rr_seconds"] <= 0.50) & (f["s_timing"] < 0.14)
    return eligible, close


def scores(x, models):
    values = {name: margin(x, models[name]) for name in ("graph", "temporal", "node")}
    values["full"] = np.mean(list(values.values()), axis=0)
    return values


def select(x, values, limits, mode="full"):
    eligible, close = masks(x)
    score = values[mode]
    strong = np.minimum(score, values["graph"]) if mode == "full" else score
    change = eligible & ((close & (score > limits[mode][0])) | (strong > limits[mode][1]))
    return change


def revise(prior, keep, idx, x, values, limits, mode="full"):
    if (
        prior.ndim != 1
        or keep.dtype != bool
        or keep.shape != prior.shape
        or idx.shape != (len(x),)
        or not np.issubdtype(idx.dtype, np.integer)
        or (np.diff(idx) <= 0).any()
        or (idx < 0).any()
        or (idx >= len(prior)).any()
        or not keep[idx].all()
        or (prior[idx] != 2).any()
        or any(v.shape != idx.shape or not np.isfinite(v).all() for v in values.values())
    ):
        raise ValueError("Invalid graph candidates")
    result = prior.copy()
    result[idx[select(x, values, limits, mode)]] = 1
    return result
