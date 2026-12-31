"""One-pass residual S verification using distinct local and cross-patient evidence."""

import numpy as np
from src.ibv_features import MEASURES

ROUTES = ("displaced", "recurrent", "isolated")
FIELDS = MEASURES + "dist_n dist_s dist_v margin minimum fraction score limit".split()


def evidence(d):
    minimum = np.minimum.reduce([d["v_short"], d["v_wide"], d["v_slope"]])
    fraction = (1 + d["coupling"]) / (2 + d["peers"])
    common = d["valid"] & (d["band"] > 3) & (d["jitter"] < 0.06) & (d["pre"] > 0.35)
    # A previous V proposal can be displaced from the final S timestamp.
    displaced = (
        (d["call"] == 2)
        & (d["height"] > 1.5)
        & (d["wide"] < 0.8)
        & (d["post"] > 0.95)
        & (d["post"] > 1.6 * d["pre"])
        & (d["v_wide"] > 0.95)
        & (d["v_short"] > 0.95)
    )
    recurrent = (
        (d["call"] == 1)
        & (d["pre"] > 0.4)
        & (d["wide"] < 0.9)
        & (d["coupling"] >= 5)
        & (d["broad"] < 0.8)
        & (minimum > 0.95)
    )
    isolated = (
        (d["call"] == 1)
        & (d["repeat"] == 0)
        & (d["local"] == 0)
        & (d["coupling"] >= 5)
        & (abs(d["left"] + d["right"] - 2) < 0.15)
        & (d["regular"] < 0.06)
    )
    gates = common[:, None] & np.column_stack([displaced, recurrent, isolated])
    # Moderate disagreement can only be overcome by highly consistent coupling.
    score = minimum + 0.25 * (fraction - 0.75) + 0.2 * np.minimum(d["margin"], 0)
    scores = np.column_stack([d["margin"], d["margin"], score])
    return gates, scores, minimum, fraction


def policy(grid, d, frozen):
    p, pred = grid
    ix = np.flatnonzero(pred == 1)
    if len(p) != len(pred) or (np.diff(p) <= 0).any() or len(ix) != len(d["valid"]):
        raise ValueError("Invalid timeline or residual calls")
    if "peaks" in d and not np.array_equal(d["peaks"], p[ix]):
        raise ValueError("Misaligned S candidates")
    limits = np.asarray(frozen["limits"])
    if limits.shape != (3,) or not np.isfinite(limits).all() or tuple(frozen["routes"]) != ROUTES:
        raise ValueError("Invalid verification limits")
    gates, scores, minimum, fraction = evidence(d)
    gates &= np.isfinite(scores)
    route = np.argmax(np.where(gates, scores - limits, -np.inf), axis=1)
    selected = gates & (scores > limits)
    active = selected.any(axis=1)
    grids = {"previous": grid}
    for name, change in (
        ("exact_time", active & (d["offset"] == 0)),
        (
            "local_only",
            gates[:, :2].any(axis=1) | (gates[:, 2] & (minimum + 0.25 * (fraction - 0.75) > limits[2])),
        ),
        ("agreement", active & (d["margin"] > 0)),
        ("strict", (gates & (scores > limits + 0.025)).any(axis=1)),
        ("adaptive", active),
    ):
        out = pred.copy()
        out[ix[change]] = 2
        grids[name] = (p, out)
    return grids, dict(
        d,
        eligible=gates.any(axis=1),
        route=route,
        minimum=minimum,
        fraction=fraction,
        score=scores[np.arange(len(ix)), route],
        limit=limits[route],
    )
