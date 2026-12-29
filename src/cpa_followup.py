"""Preserve the frozen policy and separately test moderate RR vote ratios."""

import numpy as np
from src.cpa import measure, combine
from src.encoder_rank import revise
from src.ccm import risks


def extend(a, d, raw, cfg):
    masks, s = combine(a, d, raw, cfg)
    p, q, h, x, v, m = [a[k] for k in ("prob", "previous", "shifted", "x", "v", "mixture")]
    yes, no = v[:, 6:8].T
    # Avoid extrapolating confidence from a near-unanimous set of correlated votes.
    agree = (
        (p[:, 1] > 0.8)
        & (p[:, 2] < 0.03)
        & (q[:, 1] > 0.75)
        & (m > 0.65)
        & (x[:, 0] < 0.65)
        & (x[:, 1] < 1.1)
        & (yes >= 5)
        & (yes <= 3 * no)
        & (yes >= no)
        & (d[:, 1] < d[:, 0])
        & (d[:, 1] < 1.2 * d[:, 2])
    )
    # Increase the shifted prior weight for less discordant evidence.
    weight = 0.5 * np.exp(-4 * np.abs(h[:, 1] - p[:, 1]))
    pooled = p + weight[:, None] * (h - p)
    keep, change = risks(pooled)
    extra = (~masks["full"]) & agree & (s["ood"] <= 1) & (keep - change > s["limit"])
    masks["original"] = masks["full"]
    masks["full"] = masks["original"] | extra
    for key, value in dict(
        probabilities=pooled,
        keep_cost=keep,
        change_cost=change,
        benefit=keep - change,
        route=np.full(len(p), 5),
        verified=agree,
    ).items():
        s[key][extra] = value[extra]
    s["eligible"] = s["eligible"] | agree
    return masks, s


def evaluate(a, person, cfg):
    if not isinstance(person, str) or not person:
        raise ValueError("Missing patient")
    d, raw = measure(a["x"], np.repeat(person, len(a["idx"])), np.zeros(len(a["idx"]), int), cfg["bank"])
    masks, s = extend(a, d, raw, cfg)
    return {k: revise(a["prior"], a["keep"], a["idx"], masks[k]) for k in ("original", "full")}, s
