"""Exploratory S recovery rules after reviewing historical errors. Research only."""

import numpy as np
from src.encoder_features import COLUMNS
from src.encoder_rank import revise

ROUTES = ("hold", "sustained", "metric", "retrieval", "timing")


def guarded(a, q, r, h, limit):
    """Require corroboration beyond a high score. No labels or identifiers enter the rules."""
    prior, keep, idx = a["prior"], a["keep"], a["idx"]
    p, votes = a["prob"], a["vote"]
    margin = a["m"][:, 2, 1]
    normal = a["x"][:, COLUMNS.index("n_ssl_nearest")]
    if (
        h.shape != (len(idx), 2)
        or votes.shape != (len(idx), 4)
        or any(v.shape != idx.shape for v in (q, r, normal, margin, p))
        or not all(np.isfinite(v).all() for v in (q, p, normal, votes, h, margin))
        or ((q < 0) | (q > 1) | (p < 0) | (p > 1)).any()
    ):
        raise ValueError("Invalid evidence")
    distant = normal > 0.5
    positive = h.min(1) > 0
    sustained = (r == 1) & (q > limit[1])
    metric = positive & (((q > 0.95) & distant) | ((q > 0.85) & (margin > 0.2)))
    retrieval = (q > 0.6) & (p > 0.7) & (margin > 0.15) & (normal > 0.6)
    timing = (r == 1) & (q > 0.5) & (p > 0.5) & (votes[:, :3].min(1) > 0.7) & distant & (margin > 0.1)
    route = np.select([sustained, metric, retrieval, timing], [1, 2, 3, 4], 0)
    return revise(prior, keep, idx, route > 0), route
