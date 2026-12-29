"""Retrospective SVDB sensitivity analysis. Keep the original flags visible."""

import numpy as np
from scipy.special import expit
from src.encoder_rank import revise
from src.mve import logits, probabilities, decide

ROUTES = ("hold", "locked", "short", "pause")


def consensus(x, mean, sd, svdb, offset=0.0):
    """Check QRS and joint neighbours separately for short runs and long returns."""
    if (
        x.shape != (len(mean), 65)
        or sd.shape != mean.shape
        or not np.isfinite(x).all()
        or not np.isfinite(mean + sd).all()
        or ((mean < 0) | (mean > 1) | (sd < 0)).any()
    ):
        raise ValueError("Invalid view scores")
    coupling, pause = x[:, 0], x[:, 1]
    qrs, joint = x[:, 36], x[:, 58]
    supported = svdb & (mean > 0.30 + offset) & (sd < 0.25 - offset)
    short = (
        (coupling < 0.75 - offset)
        & (pause < 1.0 - offset)
        & (joint > 0.6 + offset)
        & (qrs > 0.5 + offset)
    )
    long = (
        (coupling < 0.7 - offset)
        & (pause > 1.3 + offset)
        & (joint > 0.75 + offset)
        & (qrs > 0.7 + offset)
    )
    return np.select([supported & short, supported & long], [2, 3], 0)


def evaluate(a, person, model):
    z = logits(a["x"], model["branches"])
    q, sd, cells = probabilities(z, a["prob"], np.repeat(person, len(z)), model["calibration"])
    locked, flag = decide(a, q, sd, cells, model["limits"])
    mean = expit(z).mean(1)
    svdb = person.startswith("svdb-")
    score = mean if svdb else q

    def changes(mask):
        return revise(a["prior"], a["keep"], a["idx"], mask)

    policies = dict(locked=locked, no_penalty=decide(a, q, np.zeros_like(sd), cells, model["limits"])[0])
    for name, offset in (("tighter", 0.05), ("looser", -0.05), ("full", 0.0)):
        route = np.where(flag, 1, consensus(a["x"], mean, sd, svdb, offset))
        policies[name] = changes(route > 0)
    policies["fixed_grid"] = changes((route > 0) & (a["prob"] >= 0))
    return policies, dict(stacked=q, score=score, mean=mean, sd=sd, route=route, cell=cells)
