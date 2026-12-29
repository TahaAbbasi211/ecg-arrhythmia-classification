"""Retrospective consensus check, with a separate recurrent morphology route."""

import numpy as np
from scipy.special import expit, logit
from src.encoder_features import COLUMNS
from src.encoder_rank import revise
from src.piv import apply


def consensus(x, m, q, r, h, v):
    f = dict(zip(COLUMNS, x.T))
    # A majority must also reach 60% local S support unless V is distant.
    strong = (np.median(v[:, :3], axis=1) > 0.60) | (f["v_ssl_nearest"] > 0.5)
    sustained = (
        (v[:, :3].min(1) > 0.55)
        & (v[:, 3] >= 10)
        & (f["n_pause"] > 0.95)
        & (f["n_ssl_nearest"] > 0.5)
        & (f["s_ssl_nearest"] < 0.18)
        & (f["s_timing"] < 0.08)
        & (f["cluster_v"] >= 0.5)
        & (f["cluster_v"] < 0.85)
        & (f["n_early"] < 0.02)
        & (f["v_rate"] < 0.15)
        & (m[:, 0, 1] > 0.08)
        & (m[:, 2, 1] > 0.09)
        & (h.min(1) > 0)
        & (q > 0.45)
    )
    return np.where(sustained, 3, np.where(strong, r, 0))


def priority(q, m):
    """Rank eligible calls by score and their refined S/V distance margin."""
    return expit(logit(np.clip(q, 0.001, 0.999)) + 10 * m[:, 2, 1])


def guarded(a, q, r, limit, h, v):
    route = consensus(a["x"], a["m"], q, r, h, v)
    return apply(a["prior"], a["keep"], a["idx"], priority(q, a["m"]), route, limit)


def protected(a, q, route, original_limit):
    """Keep ambiguous ordinary matches below the original domain threshold as V."""
    near_v = a["x"][:, COLUMNS.index("v_ssl_nearest")] <= 0.5
    veto = (route == 2) & near_v & (q <= original_limit)
    final = np.where(veto, 0, route)
    return revise(a["prior"], a["keep"], a["idx"], final > 0), final
