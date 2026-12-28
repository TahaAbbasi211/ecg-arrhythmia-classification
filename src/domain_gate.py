"""Decision policy for residual S errors. No reference or domain input."""

import numpy as np
from src.domain_graph import FIELDS


def eligibility(x):
    f = dict(zip(FIELDS, x[:, 0, 0].T, strict=True))
    common = (
        (f["n_early"] < 0.02)
        & (f["s_early"] < 0.85)
        & (f["n_pause"] > 0.7)
        & (f["width"] < 1.2)
        & (f["coupling"] < 0.8)
        & (f["sum_rr"] < 2.10)
        & (f["s_rate"] > 0.025)
        & (f["v_rate"] < 0.25)
    )
    sn = f["s_nearest_proto"]
    nn = f["n_nearest_proto"]
    vn = f["v_nearest_proto"]
    # Allow a distant N template, or require stronger S than both alternatives.
    distinct = (
        (f["s_qrs_proto"] < 0.20)
        & (f["s_timing_proto"] < 0.20)
        & (f["n_qrs_proto"] > 0.10)
        & (sn < nn * 0.5)
        & (f["v_rate"] < 0.15)
    )
    close = (
        (sn < 0.6 * vn)
        & (sn < 0.6 * nn)
        & (f["s_timing_proto"] < 0.05)
        & (f["s_qrs_proto"] < 0.1)
        & (vn > 0.05)
    )
    return common & (distinct | close)


def decide(prior, keep, idx, x, stats, limit):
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
        or x.shape[1:] != (5, 5, len(FIELDS))
        or not np.isfinite(x).all()
        or len(stats) != 3
        or any(v.shape != idx.shape or not np.isfinite(v).all() for v in stats)
    ):
        raise ValueError("Invalid domain decision grid")
    ok = eligibility(x)
    out = prior.copy()
    out[idx[ok & (stats[2] > limit)]] = 1
    return out, ok
