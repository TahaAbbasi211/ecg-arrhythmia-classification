"""Conservative decision and patient-level review ranking for residual V calls."""

import numpy as np
from src.encoder_features import COLUMNS, DIM


def gates(x):
    if x.ndim != 2 or x.shape[1] != len(COLUMNS) + DIM or not np.isfinite(x).all():
        raise ValueError("Invalid encoder features")
    f = dict(zip(COLUMNS, x[:, : len(COLUMNS)].T, strict=True))
    # Define disjoint morphology strata without using reference labels.
    early = (f["n_early"] < 0.02) & (f["coupling"] < 0.80) & (f["s_local"] > 0.02) & (f["width"] < 1.20)
    match = (f["s_ssl_nearest"] < f["v_ssl_nearest"]) & (f["s_ssl_nearest"] < f["n_ssl_nearest"])
    narrow = (f["width_rank"] < 0.30) & (f["s_timing"] < 0.10)
    recurring = (f["cluster_v"] < 0.85) & (f["s_timing"] < 0.12) & (f["n_pause"] > 0.80)
    return np.select([early & match, early & narrow, early & recurring], [1, 2, 3], 0)


def calibrate(scores, y, strata):
    # A missing class in calibration prevents automatic changes in that stratum.
    limits = np.ones(4)
    for k in (1, 2, 3):
        use = strata == k
        neg = scores[use & (y != 1)]
        if len(neg) >= 5 and (use & (y == 1)).sum() >= 3:
            limits[k] = max(0.75, float(neg.max()) + 0.025)
    return limits


def rank(scores, budget):
    if scores.ndim != 1 or not np.isfinite(scores).all() or budget < 0:
        raise ValueError("Invalid review budget or scores")
    return np.argsort(-scores, kind="stable")[:budget]


def revise(prior, keep, idx, mask):
    if (
        prior.ndim != 1
        or keep.dtype != bool
        or keep.shape != prior.shape
        or idx.ndim != 1
        or mask.shape != idx.shape
        or mask.dtype != bool
        or not np.issubdtype(idx.dtype, np.integer)
        or (np.diff(idx) <= 0).any()
        or (idx < 0).any()
        or (idx >= len(prior)).any()
        or not keep[idx].all()
        or (prior[idx] != 2).any()
    ):
        raise ValueError("Invalid residual V grid")
    updated = prior.copy()
    updated[idx[mask]] = 1
    return updated
