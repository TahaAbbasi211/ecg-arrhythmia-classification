"""Exploratory policy developed after LOPO. Evaluate separately on new signals."""

import numpy as np
from src.encoder_features import COLUMNS
from src.encoder_rank import gates


def propose(x, score):
    gates(x)
    if score.shape != (len(x),) or not np.isfinite(score).all():
        raise ValueError("Invalid encoder scores")
    f = dict(zip(COLUMNS, x[:, : len(COLUMNS)].T, strict=True))
    # One distinctive S match with a gap to the other neighbors.
    distinct = (
        (f["s_ssl_nearest"] < 0.10)
        & (f["s_ssl_nearest"] < f["v_ssl_nearest"])
        & (f["n_ssl_nearest"] > 0.8)
        & (f["s_ssl_top3"] > 0.25)
        & (f["width"] < 1.2)
        & (score > 0.30)
    )
    # Require consistent timing and low V burden for the high score route.
    rhythm = (score > 0.75) & (f["s_timing"] < 0.04) & (f["cluster_v"] < 0.10) & (f["v_rate"] < 0.15)
    return distinct | rhythm
