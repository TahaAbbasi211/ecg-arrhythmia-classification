"""Retrospective checks for retrieval agreement and repeated shapes."""

import numpy as np
from src.cpr import decisions
from src.encoder_features import COLUMNS
from src.encoder_rank import revise


def guarded(prior, keep, idx, x, h, q):
    initial = decisions(x, h, q)
    f = dict(zip(COLUMNS, x.T))
    support = (
        (h[:, 1] > 0.05)
        & (h[:, 3] > 0.10)
        & (f["width"] >= 0.8)
        & (f["s_local"] > 0.01)
        & (f["s_timing"] < 0.2)
    )
    # The low-score distinctive route lacked supporting examples.
    ordinary = support & (initial >= 2)
    # A V-rich cluster needs separation from both alternate classes,
    # early timing and a closer local S exemplar than the nearest V.
    repeated = (
        support
        & (q > 0.8)
        & (h[:, 0] > 0.05)
        & (h[:, 2] > 0.05)
        & (f["cluster_v"] >= 0.5)
        & (f["cluster_v"] < 0.85)
        & (f["n_early"] < 0.02)
        & (f["v_rate"] < 0.15)
        & (f["s_timing"] < 0.08)
        & (f["n_pause"] > 0.95)
        & (f["n_ssl_nearest"] > 0.5)
        & (f["s_ssl_nearest"] < 0.15)
        & (f["s_ssl_nearest"] < f["v_ssl_nearest"])
    )
    route = np.where(ordinary, initial, repeated.astype(int))
    return revise(prior, keep, idx, route > 0), route
