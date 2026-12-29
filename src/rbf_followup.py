"""Exploratory extension for high prior agreement with weak local S votes."""

import numpy as np
from src.ccm import risks
from src.encoder_rank import revise
from src.rbf import distances, evaluate


def followup(a, person, cfg):
    policies, s = evaluate(a, person, cfg)
    x, v, p, q = a["x"], a["v"], a["prob"], a["previous"]
    risks(q)
    agree = (
        (p[:, 1] > 0.95)
        & (p[:, 2] < 0.03)
        & (q[:, 1] > 0.7)
        & (a["mixture"] > 0.8)
        & (x[:, 0] < 0.8)
        & (x[:, 1] < 1.3)
        & (x[:, 2] < 2.1)
        & (v[:, 6] >= 10)
    )
    idx = a["idx"]
    active = np.flatnonzero(agree)
    # Retain donor separation from N even when V and S are close.
    d = distances(x[active], np.repeat(person, len(active)), cfg["donors"])
    verified = np.zeros(len(idx), bool)
    verified[active] = (
        (d[:, 1] < cfg["radius"]) & (d[:, 1] < 0.95 * d[:, 0]) & (d[:, 1] < 1.05 * d[:, 2])
    )
    prior = cfg["weight"] * p + (1 - cfg["weight"]) * a["shifted"]
    keep, change = risks(prior)
    penalty = 0.25 * np.abs(p[:, 1] - q[:, 1])
    limit = 0.75 + penalty
    primary = policies["full"][idx] == 1
    extra = agree & verified & (keep - change > limit) & ~primary
    calls = revise(a["prior"], a["keep"], idx, primary | extra)
    out = dict(s)
    for k, value in dict(
        probabilities=prior,
        benefit=keep - change,
        limit=limit,
        keep_cost=keep,
        change_cost=change,
        route=np.full(len(idx), 4),
        verified=verified,
    ).items():
        out[k] = s[k].copy()
        out[k][extra] = value[extra]
    out["extra"] = extra
    return policies["full"], calls, out
