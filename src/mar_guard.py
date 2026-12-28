"""Exploratory veto and separately identified local extension after historical replay."""

import numpy as np
from src.encoder_features import COLUMNS
from src.encoder_rank import revise
from src.mar import decide


def guarded(prior, keep, idx, x, h, m, p, q, limit):
    _, route = decide(prior, keep, idx, x, h, m, q, limit)
    strong = (m[:, 0, 1] > 0.08) & (m[:, 2, 1] > 0.11)
    restricted = np.where(strong, route, 0)
    # This additional route was designed after observing historical outcomes.
    # It has no conformal guarantee and is reported separately.
    f = dict(zip(COLUMNS, x.T))
    s, v = f["s_ssl_nearest"], f["v_ssl_nearest"]
    local = (
        (q > limit)
        & (p > 0.5)
        & (f["n_early"] < 0.02)
        & (f["s_timing"] < 0.12)
        & (s < 0.30)
        & (s < 0.5 * v)
        & (v > 0.4)
        & (f["v_rate"] < 0.05)
        & (m[:, 0, 1] > -0.05)
        & (m[:, 2, 1] > -0.05)
    )
    routes = np.where((restricted == 0) & local, 3, restricted)
    return revise(prior, keep, idx, routes > 0), routes
