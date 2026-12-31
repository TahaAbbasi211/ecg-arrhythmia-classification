"""Adaptive S-to-V gates based on within-record QRS consensus."""

import numpy as np
from src.mcg_features import consensus

ROUTES = ("amplitude", "learned")
FIELDS = "l r relative amplitude v_match v_support fraction consensus neighbors agreement consistency prototype typical dispersion span strength floor score limit".split()


def inputs(d):
    gap = abs(d["l"] + d["r"] - 2)
    return np.column_stack(
        [
            d["fraction"],
            d["consensus"],
            d["prototype"],
            d["agreement"],
            d["normal_fit"],
            d["local_fit"],
            d["derivative"],
            np.clip(d["contrast"], -0.5, 0.5),
            np.clip(d["width"], 0, 2),
            np.minimum(d["snr"] / 30, 1),
            d["pcorr"],
            d["scatter"],
            gap,
            d["l"],
            d["v_match"],
            np.log1p(d["burden"]) / 5,
        ]
    )


def candidates(d):
    gap = abs(d["l"] + d["r"] - 2)
    base = (
        d["safe"]
        & (d["band1"] > 3)
        & (d["jitter"] < 0.065)
        & (d["displacement"] < 0.035)
        & (d["snr"] > 4)
        & (d["l"] > 0.4)
        & (d["l"] < 0.88)
        & (d["r"] > 1.08)
        & (d["r"] < 1.6)
        & (gap < 0.18)
        & (d["scatter"] < 0.12)
        & (d["v_match"] > 0.95)
        & (d["consensus"] > 0.94)
        & (d["anchors"] >= 30)
    )
    core = (
        base
        & (d["neighbors"] >= 2)
        & (d["agreement"] > 0.6)
        & (d["prototype"] > 0.94)
        & (d["consistency"] > 0.96)
        & (d["dispersion"] < 0.12)
        & (d["span"] > 30)
    )
    # Keep absolute quality and upstream V match gates even on strong clusters.
    strength = (
        np.minimum(d["neighbors"] / 5, 1)
        * d["agreement"]
        * np.clip((d["consistency"] - 0.94) / 0.05, 0, 1)
        * np.clip((d["prototype"] - 0.90) / 0.06, 0, 1)
        * np.clip(1 - 2 * d["dispersion"], 0, 1)
    )
    floor = 0.35 - 0.23 * strength
    paths = np.column_stack(
        [(d["relative"] > 1.12) & (d["support"] >= 3), (d["neighbors"] >= 3) & (d["local_fit"] < 0.98)]
    )
    amplitude = (
        0.5 * np.minimum(d["typical"], 2)
        + 0.5 * np.minimum(d["amplitude"], d["relative"])
        + 0.25 * np.clip(d["ratio_z"] / 5, 0, 1)
        - gap
        - d["scatter"]
        + 0.2 * strength
    )
    return core, paths, strength, floor, amplitude


def policy(grid, d, frozen):
    p, pred = grid
    ix = np.flatnonzero(pred == 1)
    if len(p) != len(pred) or len(d["l"]) != len(ix) or (np.diff(p) <= 0).any():
        raise ValueError("Invalid timeline or residual calls")
    record = dict(d, peaks=p[ix], burden=np.full(len(ix), len(ix)))
    record.update(consensus(record))
    core, paths, strength, floor, amp = candidates(record)
    cfg = frozen["model"]
    learned = inputs(record) @ np.asarray(cfg["coef"]) + cfg["intercept"]
    scores = np.column_stack([amp, learned])
    limits = np.asarray(frozen["limits"])
    if limits.shape != (2,) or not np.isfinite(limits).all() or tuple(frozen["routes"]) != ROUTES:
        raise ValueError("Invalid consensus thresholds")
    valid = paths & core[:, None] & np.isfinite(scores)
    eligible = valid & (d["fraction"] > floor)[:, None]
    margin = np.where(eligible, scores - limits, -np.inf)
    route = margin.argmax(axis=1)
    best = (np.arange(len(ix)), route)
    out = {"previous": grid}
    for name, change in (
        ("fixed_gate", ((margin > 0).any(axis=1) & (d["fraction"] > 0.35))),
        ("amplitude_only", margin[:, 0] > 0),
        ("learned_only", margin[:, 1] > 0),
        ("strict", (margin > 0.10).any(axis=1)),
        ("adaptive", (margin > 0).any(axis=1)),
    ):
        updated = pred.copy()
        updated[ix[change]] = 2
        out[name] = (p, updated)
    return out, dict(
        record,
        eligible=eligible.any(axis=1),
        route=route,
        strength=strength,
        floor=floor,
        score=scores[best],
        limit=limits[route],
    )
