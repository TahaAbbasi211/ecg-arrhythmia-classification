"""Selective verification for competing beat-to-beat timing and morphology cues."""

import numpy as np
from src.bcm_features import EXTRA

ROUTES = ("ambiguous", "distinct", "large")
FIELDS = EXTRA + "amplitude snr margin early stable elevated score limit".split()


def evidence(d):
    good = (
        (d["context_ok"] > 0)
        & (d["usable"] > 0)
        & (d["snr"] > 15)
        & (d["normal_pair"] == 2)
        & (d["support_n"] == 0)
        & (d["v_seeds"] >= 10)
    )
    intermediate = good & (d["level"] > 0.55) & (d["level"] < 1.85) & (d["support_v"] >= 1)
    margin = np.where(d["valid"], d["margin"].clip(-0.5, 0.5), 0.0)
    ambiguous = (
        intermediate
        & (d["call"] == 1)
        & (abs(d["shape_gap"]) < 0.15)
        & (d["pause_ratio"] > 1.3)
        & (d["coupling_ratio"] < 0.65)
        & (d["instability"] < 0.2)
        & (d["rhythm"] > 0.45)
        & (d["recovery_v"] > 0.7)
    )
    distinct = (
        intermediate
        & (d["shape_gap"] > 0.15)
        & (d["width_ratio"] < 0.925)
        & (d["rhythm"] > 0.25)
        & (margin > 0)
    )
    large = (
        good
        & (d["level"] > 1.6)
        & (d["call"] == 2)
        & (d["recovery_v"] > 0.9)
        & (d["shape_gap"] > 0.2)
        & (d["prev_fit"] > 0.95)
        & (d["next_fit"] > 0.97)
        & (d["rhythm"] > 0.1)
    )
    # With nearly indistinguishable QRS shapes, seek one independent cue.
    early = 5 * (0.53 - d["coupling_ratio"])
    stable = 3 * np.minimum(0.06 - d["instability"], margin)
    elevated = 2 * (d["level"] - 1.3)
    cue = np.maximum.reduce([early, stable, elevated])
    combined = cue + 0.05 * (d["context"] - 0.8)
    contrast = 0.5 * d["context"] + 0.3 * d["shape_gap"] + 0.2 * margin
    gates = np.column_stack([ambiguous, distinct, large])
    scores = np.column_stack([combined, contrast, d["context"]])
    return gates, scores, dict(early=early, stable=stable, elevated=elevated)


def policy(grid, d, frozen):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if len(p) != len(pred) or (np.diff(p) <= 0).any() or not np.array_equal(d["peaks"], p[ids]):
        raise ValueError("Invalid timeline or residual calls")
    limits = np.asarray(frozen["limits"])
    if limits.shape != (3,) or not np.isfinite(limits).all() or tuple(frozen["routes"]) != ROUTES:
        raise ValueError("Invalid evidence limits")
    gates, scores, cues = evidence(d)
    gates &= np.isfinite(scores)
    route = np.argmax(np.where(gates, scores - limits, -np.inf), axis=1)
    active = (gates & (scores > limits)).any(axis=1)

    def substitute(**changes):
        use, score, _ = evidence(dict(d, **changes))
        return (use & (score > limits)).any(axis=1)

    grids = {"previous": grid}
    for name, change in (
        ("shape_head", substitute(context=d["morphology"])),
        ("rhythm_head", substitute(context=d["rhythm"])),
        ("no_retrieval", substitute(margin=np.zeros(len(ids)))),
        ("strict", (gates & (scores > limits + 0.025)).any(axis=1)),
        ("adaptive", active),
    ):
        out = pred.copy()
        out[ids[change]] = 2
        grids[name] = (p, out)
    return grids, dict(
        d,
        **cues,
        eligible=gates.any(axis=1),
        route=route,
        score=scores[np.arange(len(ids)), route],
        limit=limits[route],
    )
