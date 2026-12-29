"""Historical hypotheses frozen before the MGH/MF comparison."""

import numpy as np
from scipy.special import betaincinv
from src.encoder_rank import revise
from src.hba import evidence, decisions

ROUTES = ("hold", "locked", "supported", "review")
SCORES = ("previous", "flat", "bayes", "mixed", "balanced", "local")
MODES = ("locked", "full", "reviewed", "tighter", "looser", "no_abstention")


def consensus(a, stats, flag, domain, offset=0.0):
    v, x = a["v"], a["x"]
    both = np.minimum(v[:, 1], v[:, 4])
    support = a["support"]
    extra = (
        (stats["score"] > 0.62 + offset)
        & (stats["lower"] > 0.55 + offset)
        & (both > 0.55 + offset)
        & (support > 0.60 + offset)
        & (stats["sd"] < 0.15 - offset)
        & (a["mixed"] > 0.80 + offset)
    )
    # A beta summary of neighbouring predicted S vs V calls, not ground-truth correctness.
    # This route is review-only because the underlying S probabilities can be low.
    lcb = betaincinv(1 + v[:, 6], 1 + v[:, 7], 0.05)
    review = (
        (domain == "svdb")
        & (x[:, 0] < 0.70 - offset)
        & (x[:, 1] > 1.20 + offset)
        & (both > 0.60 + offset)
        & (v[:, 6] >= 40)
        & (support > 0.65 + offset)
        & (stats["sd"] < 0.16 - offset)
        & (lcb > 0.70 + offset)
    )
    return np.select([flag, extra, review], [1, 2, 3], 0)


def evaluate(a, person, cfg):
    domain = person.partition("-")[0]
    stats = evidence(a, cfg["models"], domain)
    locked, flag = decisions(a, stats, cfg["risk"]["limit"])

    def change(mask):
        return revise(a["prior"], a["keep"], a["idx"], mask)

    route = consensus(a, stats, flag, domain)
    policies = dict(
        locked=locked,
        full=change((route == 1) | (route == 2)),
        reviewed=change(route > 0),
        tighter=change(consensus(a, stats, flag, domain, 0.025) > 0),
        looser=change(consensus(a, stats, flag, domain, -0.025) > 0),
        no_abstention=change(stats["bayes"] > 0.5),
    )
    # Compare conservative calibration alternatives on the same candidates.
    v = a["v"]
    balanced = (stats["bayes"] + a["mixed"]) / 2
    count = v[:, 6] + v[:, 7]
    fraction = (1 + v[:, 6]) / (2 + count)
    weight = 0.25 * count / (40 + count) * np.minimum(v[:, 1], v[:, 4])
    local = balanced + weight * (np.minimum((v[:, 1] + v[:, 4]) / 2, fraction) - balanced)
    return policies, dict(**stats, route=route, balanced=balanced, local=local, previous=a["mixed"])
