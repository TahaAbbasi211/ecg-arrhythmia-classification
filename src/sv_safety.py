"""Conservative S overrides for early or potentially compensatory intervals."""

import numpy as np
from src.sv_boundary import predict, select
from src.sv_clusters import FIELDS


def supported(x):
    """Require corroborating P and rhythm evidence when V calls recur locally."""
    f = dict(zip(FIELDS, x.T, strict=True))
    noncompensatory = (f["sum_rr"] < 1.90) & (f["S_pre"] < 0.20) & (f["S_rr"] < 0.10)
    return (f["coupling"] >= 0.55) & ((f["v_rate"] < 0.025) | noncompensatory)


def guarded(prior, keep, idx, x, cfg, adaptive=True):
    _, score = predict(prior, keep, idx, x, cfg, adaptive)
    eligible = np.where(supported(x), score, -np.inf)
    out = prior.copy()
    threshold = cfg["limit" if adaptive else "fixed_limit"]
    out[idx[select(eligible, threshold, cfg["cap"])]] = 1
    return out, eligible
