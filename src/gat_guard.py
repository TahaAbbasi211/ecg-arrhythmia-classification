"""Revised gates after the historical replay. Only retained V calls can change."""

import numpy as np
from src.gat_gate import decide
from src.percentile_gat import COLUMNS


def guarded(prior, keep, idx, x, stats, limit, mode="full"):
    if mode not in ("initial", "mean", "fixed", "full"):
        raise ValueError("Unknown gate")
    # Keep the original policy and input checks reproducible.
    initial = decide(prior, keep, idx, x, stats, limit)
    if mode == "initial":
        return initial
    f = dict(zip(COLUMNS, x[:, 0, 0].T, strict=True))
    mean, sd, low = stats[0]
    smooth, spread, floor = stats[1]
    direct = (f["s_support"] > f["v_support"]) & (f["s_qrs"] < 0.15)
    cluster = (f["cluster_v"] < 0.10) | (f["cluster_s"] >= f["cluster_v"]) | direct
    common = (
        ((f["s_local"] > 0) | (f["s_support"] > 0))
        & (f["cluster_v"] < 0.2)
        & (f["width"] < 1.45)
        & (f["coupling"] < 0.8)
        & (f["sum_rr"] < 2.10)
        & (f["s_timing"] < 0.18)
    )
    similar = direct & (f["s_timing"] < 0.04) & (f["s_qrs"] < 0.10)
    if mode == "fixed":
        # Replace rank comparisons with ratios. Leave the trained nodes intact.
        common &= (f["coupling"] < 0.72) & (f["pause"] > 1.10) & (f["width"] < 1.2)
        early = f["coupling"] < 0.65
        long_pause = f["pause"] > 1.2
        backup = ((f["width"] <= 0.9) & (f["coupling"] < 0.60)) | (similar & (f["pause"] > 1.25))
    else:
        common &= (
            (f["n_early"] < 0.04)
            & (f["s_early"] < 0.95)
            & (f["n_pause"] > 0.80)
            & (f["width_rank"] < 0.90)
            & (f["s_pause"] > 0.15)
        )
        early = f["s_early"] < 0.40
        long_pause = f["n_pause"] > 0.85
        backup = ((f["width_rank"] <= 0.05) & (f["s_early"] < 0.12)) | (similar & (f["n_pause"] > 0.90))
    primary = cluster & ((f["v_rate"] < 0.15) | (direct & (f["cluster_v"] < 0.1) & long_pause))
    # For high V burden require simultaneous evidence in both ensembles.
    consensus = direct & early
    normal = direct & (f["normal_error"] < 0.08)
    if mode == "mean":
        first, second = mean, smooth
        allow_first = allow_second = np.ones(len(x), bool)
    else:
        first, second = mean - sd, smooth - spread
        allow_first, allow_second = low > 0, floor > 0
    # Compare margins against a shared cutoff. Close normal morphology
    # permits a 0.25 lower threshold for the regularized ensemble.
    routes = [
        (primary & allow_first, first),
        (primary & (mean > 0) & allow_second & (backup | normal), second + 0.25 * normal),
        (consensus & allow_first & allow_second, np.minimum(first, second)),
    ]
    best = np.maximum.reduce([np.where(mask, value, -np.inf) for mask, value in routes])
    eligible = common & np.isfinite(best)
    out = prior.copy()
    out[idx[eligible & (best > limit)]] = 1
    return out, np.where(np.isfinite(best), best, np.nan), eligible
