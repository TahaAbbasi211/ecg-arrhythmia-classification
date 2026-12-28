"""Gate graph-attention corrections by patient-relative ranks and model disagreement."""

import numpy as np
from src.percentile_gat import COLUMNS, evidence


def ensembles(x, models, uniform=False):
    return tuple(evidence(x, models[name], uniform) for name in ("standard", "regularized"))


def boundary(x, stats, mode="full"):
    f = dict(zip(COLUMNS, x[:, 0, 0].T, strict=True))
    mean, sd, low = stats[0]
    smooth, spread, floor = stats[1]
    direct = (f["s_support"] > f["v_support"]) & (f["s_qrs"] < 0.15)
    cluster = (f["cluster_v"] < 0.10) | (f["cluster_s"] >= f["cluster_v"]) | direct
    eligible = (
        cluster
        & ((f["s_local"] > 0) | (f["s_support"] > 0))
        & (f["width"] < 1.45)
        & (f["coupling"] < 0.8)
        & (f["sum_rr"] < 2.10)
        & (f["s_timing"] < 0.18)
    )
    similar = (f["s_timing"] < 0.04) & (f["s_qrs"] < 0.1) & (f["s_support"] > f["v_support"])
    if mode == "fixed":
        eligible &= (
            (f["coupling"] < 0.72) & (f["pause"] > 1.10) & (f["width"] < 1.2) & (f["v_rate"] < 0.15)
        )
        backup = ((f["width"] <= 0.90) & (f["coupling"] < 0.60)) | (similar & (f["pause"] > 1.25))
    else:
        eligible &= (
            (f["n_early"] < 0.04)
            & (f["s_early"] < 0.95)
            & (f["n_pause"] >= 0.55)
            & (f["width_rank"] < 0.99)
            & (f["s_pause"] > 0.15)
            & ((f["v_rate"] < 0.15) | (direct & (f["cluster_v"] < 0.1) & (f["n_pause"] > 0.85)))
        )
        backup = ((f["width_rank"] <= 0.05) & (f["s_early"] < 0.12)) | (similar & (f["n_pause"] > 0.90))
    backup &= mean > 0
    if mode == "mean":
        score = np.where(backup, np.maximum(mean, smooth), mean)
    else:
        # Positive worst-seed evidence is required for the selected route.
        backup &= floor > 0
        eligible &= (low > 0) | backup
        score = np.where(
            backup & ((low <= 0) | (smooth - spread > mean - sd)), smooth - spread, mean - sd
        )
    return score, eligible


def decide(prior, keep, idx, x, stats, limit, mode="full"):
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
        or not np.isfinite(limit)
        or not np.isfinite(x).all()
        or any(v.shape != idx.shape or not np.isfinite(v).all() for family in stats for v in family)
    ):
        raise ValueError("Invalid attention input")
    score, eligible = boundary(x, stats, mode)
    out = prior.copy()
    out[idx[eligible & (score > limit)]] = 1
    return out, score, eligible
