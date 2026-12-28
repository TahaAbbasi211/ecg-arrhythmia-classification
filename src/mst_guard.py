"""Retrospective morphology guard. Keep the original policy for paired audits."""

import numpy as np
from src.encoder_features import COLUMNS
from src.encoder_rank import revise
from src.mst_policy import decide


def guarded(prior, keep, idx, x, logits, cfg, raw=False):
    # For rare matches use a fixed floor near the fitting beat prevalence
    # and additionally require a strict majority of independent seed votes.
    _, p, spread, route = decide(prior, keep, idx, x, logits, dict(cfg, prevalence=0.10), raw)
    f = dict(zip(COLUMNS, x[:, : len(COLUMNS)].T, strict=True))
    s = f["s_ssl_nearest"]
    v = f["v_ssl_nearest"]
    votes = logits[:, :, 1] > np.logaddexp(logits[:, :, 0], logits[:, :, 2])
    distinct = (route == 1) & (votes.mean(0) > 0.5)
    rhythm = (route == 2) & (2 * s < v) & ((s < 0.05) | (v > 0.5))
    high = (p > cfg["limit"]) & (s < 0.10) & (f["s_timing"] < 0.04)
    approved = np.select([distinct, rhythm, high], [1, 2, 3], 0)
    return revise(prior, keep, idx, approved > 0), p, spread, approved
