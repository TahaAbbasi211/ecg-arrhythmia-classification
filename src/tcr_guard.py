"""Retrospective consensus and conservative mixing after historical error review."""

import numpy as np
from src.encoder_rank import revise
from src.tcr import infer, context
from src.tcr_select import recurrent

ROUTES = ("hold", "temporal", "joint", "repeated")


def consensus(a, h, s, q, svdb, delta=0.0):
    v, x, p = a["votes"], a["x"], a["prob"]
    if (
        h.shape != (len(p), 6)
        or any(t.shape != p.shape for t in (s, q))
        or not all(np.isfinite(t).all() for t in (v, x, h, p, s, q))
    ):
        raise ValueError("Invalid consensus inputs")
    temporal = (s > 0.80 + delta) & (p > 0.50 + delta) & (h[:, 4] > 0.85 + delta)
    joint = (
        (s > 0.75 + delta)
        & (p > 0.70 + delta)
        & (h[:, 4] > 0.75 + delta)
        & (x[:, 36] > 0.80 + delta)
        & (x[:, 58] > 0.80 + delta)
    )
    # Diagnostic route for sustained bilateral RR agreement in SVDB.
    repeated = (
        svdb
        & (s > 0.40 + delta)
        & (np.minimum(v[:, 1], v[:, 4]) > 0.60 + delta)
        & (v[:, 6] >= 40)
        & (x[:, 0] < 0.70 - delta)
        & (x[:, 1] > 1.20 + delta)
        & (h[:, 1] > 0.55 + delta)
        & (q > 0.25 + delta)
    )
    return np.select([temporal, joint, repeated], [1, 2, 3], 0)


def evaluate(a, person, encoder, model):
    h = context(a, encoder)
    locked, flag, s, scores = infer(a, h, model)
    svdb = person.startswith("svdb-")
    p = a["prob"]
    q = scores["adaptive"]
    scores["mixed"] = (p + q) / 2 if svdb else 0.7 * p + 0.2 * q + 0.1 * scores["temporal"]

    def changes(mask):
        return revise(a["prior"], a["keep"], a["idx"], mask)

    policies = dict(locked=locked, recurrent=changes(recurrent(a, h, q, svdb)))
    for name, offset in (("tighter", 0.025), ("looser", -0.025), ("full", 0.0)):
        routes = consensus(a, h, s, q, svdb, offset)
        policies[name] = changes(routes > 0)
    return policies, dict(**scores, encoder=h[:, 1], support=h[:, 4], rank=s, locked=flag, route=routes)
