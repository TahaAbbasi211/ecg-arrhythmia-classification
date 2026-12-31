"""Risk-limited S-to-V corrections on the fixed VQ timeline."""

import numpy as np

ROUTES = ("low", "recurrent", "atypical")
FIELDS = "l r relative snr displacement pcorr local_fit width v_support seeds coupling fraction proto expanded consensus v_distance s_distance n_distance contrast score".split()


def evidence(d, expand=True):
    left = d["l"]
    right = d["r"]
    gap = abs(left + right - 2)
    strength = d["relative"]
    support = d["fraction"]
    fit = d["consensus" if expand else "proto"]
    common = (
        d["safe"]
        & (d["snr"] > 3)
        & (d["displacement"] < 0.034)
        & (left > 0.4)
        & (left < 0.86)
        & (right > 1.07)
        & (right < 1.55)
        & (gap < 0.205)
        & (d["jitter"] < 0.066)
        & (d["scatter"] < 0.12)
        & (d["anchors"] >= 30)
        & (d["seeds"] >= 8)
        & (d["coupling"] >= 3)
        & (support > 0.55)
        & (fit > 0.77)
    )
    if expand:
        common &= d["expanded"] >= 1
    low = common & (strength < 0.85)
    recurrent = common & (fit > 0.9) & (strength >= 0.85)
    atypical = (
        common
        & (d["v_support"] < 2)
        & (d["width"] > 1.05)
        & (strength >= 0.85)
        & (d["local_fit"] < 0.97)
        & (d["jitter"] < 0.02)
    )
    if expand:
        atypical &= d["expanded"] >= 3
    # Low-amplitude changes need a compensatory pause. The atypical route
    # emphasizes prematurity and departure from the local normal template.
    score = (
        np.column_stack(
            [
                fit
                + 0.3 * support
                - 3 * gap
                - 0.2 * abs(d["pcorr"])
                + 2 * (0.8 - left)
                + 0.35 * (1 - strength),
                support + 0.6 * fit - 0.5 * gap,
                0.2 * d["width"] + 0.4 * fit + 4 * (0.8 - left) + 0.6 * (1 - d["local_fit"]),
            ]
        )
        + d["contrast"][:, None]
    )
    valid = np.column_stack([low, recurrent, atypical]) & np.isfinite(score)
    return score, valid


def policy(grid, d, frozen):
    p, pred = grid
    ix = np.flatnonzero(pred == 1)
    limits = np.asarray(frozen["limits"])
    score, valid = evidence(d)
    if (
        len(p) != len(pred)
        or score.shape != (len(ix), 3)
        or limits.shape != (3,)
        or not np.isfinite(limits).all()
        or tuple(frozen["routes"]) != ROUTES
    ):
        raise ValueError("Invalid timeline or limits")
    margin = np.where(valid, score - limits, -np.inf)
    route = margin.argmax(axis=1)
    raw, seed = evidence(d, expand=False)
    output = {"previous": grid}
    for name, accept in (
        ("no_retrieval", (valid & (score - d["contrast"][:, None] > limits)).any(axis=1)),
        ("seed_only", (seed & (raw > limits)).any(axis=1)),
        ("strict", (margin > 0.05).any(axis=1)),
        ("adaptive", (margin > 0).any(axis=1)),
    ):
        out = pred.copy()
        out[ix[accept]] = 2
        output[name] = (p, out)
    return output, dict(
        d, route=route, score=score[np.arange(len(ix)), route], eligible=valid.any(axis=1)
    )
