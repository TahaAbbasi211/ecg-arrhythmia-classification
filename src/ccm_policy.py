"""Frozen cost-sensitive V-to-S experiments and explicit disagreement diagnostics."""

import numpy as np
from src.ccm import design, posterior, risks
from src.encoder_rank import revise

MODES = ("plain", "initial", "positive", "full", "override", "tighter", "looser")
SCORES = ("previous", "plain", "raw", "memory")
ROUTES = ("hold", "automatic", "conflict")


def gates(a, p, benefit, limit, offset=0.0):
    if (
        not np.isfinite(limit)
        or not 0 <= limit <= 1
        or not np.isfinite(benefit).all()
        or not np.isfinite(a["bank"]).all()
    ):
        raise ValueError("Invalid gate inputs")
    x, v, bank = a["x"], a["v"], a["bank"]
    # Require a short coupling interval, repeated shapes and low posterior V mass.
    context = (x[:, 0] < 0.70 - offset) & (bank[:, 2] > 0.20 + offset) & (p[:, 2] < 0.01 - offset / 5)
    reinforced = (bank[:, 0] > 0.40 + offset) & (bank[:, 2] > 0.25 + offset) & (x[:, 1] > 1.15 + offset)
    auto = context & ((benefit > limit + offset) | (reinforced & (benefit > 0.90 + offset)))
    # An exploratory extrapolation from previous automatic anchors. Keep
    # contrary evidence visible and never let this bypass the primary veto.
    repeat = (
        (bank[:, 7] > 0.40 + offset)
        & (x[:, 0] < 0.70 - offset)
        & (x[:, 1] > 1.20 + offset)
        & (v[:, 6] >= 60)
        & (v[:, 6] > 3 * v[:, 7])
    )
    return auto, repeat


def evaluate(a, person, cfg):
    models = cfg["models"]
    plain, _ = posterior(design(a, False), models["plain"])
    p, raw = posterior(design(a, True), models["memory"])
    keep, change = risks(p)
    benefit = keep - change
    k0, c0 = risks(plain)
    limit = models["memory"]["risk"]["limit"]
    auto, repeat = gates(a, p, benefit, limit)

    def revise_mask(mask):
        return revise(a["prior"], a["keep"], a["idx"], mask)

    policies = dict(
        plain=revise_mask(k0 - c0 > models["plain"]["risk"]["limit"]),
        initial=revise_mask(benefit > limit),
        positive=revise_mask(benefit > 0),
        full=revise_mask(auto),
        override=revise_mask(auto | repeat),
        tighter=revise_mask(np.logical_or(*gates(a, p, benefit, limit, 0.025))),
        looser=revise_mask(np.logical_or(*gates(a, p, benefit, limit, -0.025))),
    )
    return policies, dict(
        previous=a["mixture"],
        plain=plain[:, 1],
        raw=raw[:, 1],
        memory=p[:, 1],
        probabilities=p,
        uncalibrated=raw,
        keep_cost=keep,
        change_cost=change,
        benefit=benefit,
        route=np.select([auto, repeat], [1, 2], 0),
    )
