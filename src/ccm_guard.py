"""Follow-up to the false N changes in the first cost-based routing experiment."""

import numpy as np
from src.ccm_policy import evaluate as original, gates, ROUTES as PREVIOUS
from src.encoder_rank import revise

ROUTES = (PREVIOUS[0], "automatic", PREVIOUS[2], "density_veto")
MODES = ("original", "full", "override", "tighter", "looser")


def guarded(a, stats, limit, offset=0.0):
    p, benefit = stats["probabilities"], stats["benefit"]
    base, repeat = gates(a, p, benefit, limit, offset)
    x, density = a["x"], a["bank"][:, 2]
    # Near-identical neighbours require corroborating temporal evidence.
    corroborated = (density < 0.80 - offset) | (a["support"] > 0.50 + offset)
    # Both short intervals and a joint waveform/timing vote for S.
    short = (
        (x[:, 2] < 1.40 - offset)
        & (x[:, 58] > 0.40 + offset)
        & (density > 0.20 + offset)
        & (p[:, 2] < 0.025 - offset / 5)
        & (benefit > 0.50 + offset)
    )
    auto = (base | short) & corroborated & (benefit > 0)
    return auto, repeat


def evaluate(a, person, cfg):
    earlier, s = original(a, person, cfg)
    limit = cfg["models"]["memory"]["risk"]["limit"]
    auto, repeat = guarded(a, s, limit)

    def change(mask):
        return revise(a["prior"], a["keep"], a["idx"], mask)

    policies = dict(
        original=earlier["full"],
        full=change(auto),
        override=change(auto | repeat),
        tighter=change(guarded(a, s, limit, 0.025)[0]),
        looser=change(guarded(a, s, limit, -0.025)[0]),
    )
    s["route"] = np.select([auto, repeat, s["route"] == 1], [1, 2, 3], 0)
    return policies, s
