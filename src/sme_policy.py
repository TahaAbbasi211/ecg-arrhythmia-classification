"""Automatic research hypotheses and bounded review queues on the residual V grid."""

import numpy as np
from src.encoder_rank import revise
from src.sme import features, probabilities

SCORES = ("previous", "morphology", "rhythm", "fusion", "pooled", "mixture")
MODES = ("initial", "consensus", "full", "review", "rank_only", "tighter", "looser", "unrestricted")
ROUTES = ("hold", "consensus", "recurrent", "review")
BUDGET = 5


def select(score, eligible, budget=BUDGET):
    if (
        score.ndim != 1
        or score.shape != eligible.shape
        or eligible.dtype != bool
        or not np.isfinite(score).all()
        or not isinstance(budget, int)
        or budget < 0
    ):
        raise ValueError("Invalid review budget or priority")
    chosen = np.zeros(len(score), bool)
    ids = np.flatnonzero(eligible)
    chosen[ids[np.argsort(-score[ids], kind="stable")[:budget]]] = True
    return chosen


def gates(a, p, limit, offset=0.0):
    x, v = a["x"], a["v"]
    both = np.minimum(v[:, 1], v[:, 4])
    support = a["support"]
    q, sd = p[:, 3], p[:, 4]
    # Require corroboration beyond the original patient maximum.
    core = (q - sd > limit + offset) & (support > 0.5 + offset) & (both > 0.1 + offset)
    joint = x[:, 51] - x[:, 53]
    confirmed = (
        (q > 0.85 + offset)
        & (support > 0.55 + offset)
        & (both > 0.2 + offset)
        & (a["flat"] > 0.6 + offset)
        & ((a["p0"] > 0.85 + offset) | (joint > 0.15 + offset))
    )
    # Retrospective SVDB hypothesis. The earlier review flag is signal-derived.
    # A recurrent rhythm can disagree with the population classifiers.
    repeat = (
        (a["route"] == 3)
        & (v[:, 6] >= 60)
        & (x[:, 29] - x[:, 31] > 0.05 + offset)
        & (joint > 0.10 + offset)
        & (sd < 0.10 - offset)
        & (both > 0.60 + offset)
        & (support > 0.65 + offset)
    )
    return core | confirmed, repeat


def route(a, p, limit, budget=BUDGET):
    if (
        p.shape != (len(a["idx"]), 6)
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or not 0 <= limit <= 1
    ):
        raise ValueError("Invalid probabilities or cutoff")
    common, repeat = gates(a, p, limit)
    auto = common | repeat
    q, sd = p[:, 3], p[:, 4]
    # Prioritize likely missed S while penalizing disagreement and V-like neighbours.
    v_risk = (a["x"][:, 37] + a["x"][:, 59]) / 2
    priority = (
        0.55 * q + 0.20 * a["flat"] + 0.15 * a["support"] + 0.10 * a["local"] - 0.20 * sd - 0.15 * v_risk
    )
    prior_review = a["route"] == 3
    priority += prior_review.astype(float)
    eligible = ~auto & ((priority > 0.10) | prior_review)
    queue = select(priority, eligible, budget)
    simple = select(q, ~auto, int(queue.sum()))
    flags = np.select([common, repeat, queue], [1, 2, 3], 0)
    return flags, priority, simple


def evaluate(a, person, cfg, budget=BUDGET):
    domain = person.partition("-")[0]
    p = probabilities(features(a), np.repeat(domain, len(a["idx"])), cfg)
    limit = cfg["risk"]["limit"]
    flags, priority, simple = route(a, p, limit, budget)
    auto = (flags == 1) | (flags == 2)

    def update(mask):
        return revise(a["prior"], a["keep"], a["idx"], mask)

    policies = dict(
        initial=update(p[:, 3] - p[:, 4] > limit),
        consensus=update(flags == 1),
        full=update(auto),
        review=update(flags == 3),
        rank_only=update(simple),
        tighter=update(np.logical_or(*gates(a, p, limit, 0.025))),
        looser=update(np.logical_or(*gates(a, p, limit, -0.025))),
        unrestricted=update(p[:, 3] > 0.5),
    )
    return policies, dict(
        previous=a["mixed"],
        morphology=p[:, 0],
        rhythm=p[:, 1],
        fusion=p[:, 2],
        mixture=p[:, 3],
        spread=p[:, 4],
        pooled=p[:, 5],
        priority=priority,
        route=flags,
    )
