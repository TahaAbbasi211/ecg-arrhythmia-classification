"""Selective S-to-V decisions from direct waveform and transfer scores."""

import numpy as np
from src.cpt_features import DIRECT
from src.cpt_transfer import transfer

ROUTES = ("broadened", "inverted", "compensated")
FIELDS = DIRECT + "shape_floor joint_floor shape_mean joint_mean ok score limit".split()


def evidence(d):
    shape, joint = d["shape_floor"], d["joint_floor"]
    early, late = d["early_rr"], d["late_rr"]
    delta = d["neighbor_delta"]
    span = d["relative_span"]
    slope = d["slope_delta"]
    tail = d["tail_power"]
    polarity = d["discordance"]
    good = (
        d["ok"]
        & (early > 0.4)
        & (early < 0.8)
        & (d["flank_fit"] > 0.8)
        & (d["surrounding"] < 0.35)
        & (d["gain"] > 0.4)
        & (d["gain"] < 1.6)
    )
    broad = (
        good & (span > 1.1) & (delta > 0.1) & (delta < 0.8) & (early < 0.7) & (late > 1) & (shape > 0.03)
    )
    inverse = good & (delta > 0.85) & (slope > 1) & (polarity < -0.1) & (early < 0.75) & (tail > 0.12)
    pause = (
        good
        & (delta < 0.1)
        & (d["dispersion"] > 4)
        & (early < 0.7)
        & (late > 1.25)
        & (d["rr_sum"] > 1.8)
        & (joint > 0.3)
        & (polarity < 0)
    )
    scores = np.column_stack(
        [
            0.1 * (shape + joint) + 0.4 * (span.clip(0, 1.4) - 1) - slope - 4 * tail + polarity,
            1.5 - late + 0.15 * shape + 0.1 * delta,
            late - early + 2.5 * tail + 0.2 * joint,
        ]
    )
    gates = np.column_stack([broad, inverse, pause]) & np.isfinite(scores)
    return gates, scores


def variants(d):
    yield "floor", d
    yield "mean", dict(d, shape_floor=d["shape_mean"], joint_floor=d["joint_mean"])
    for key, step in (
        ("relative_span", 0.025),
        ("slope_delta", 0.015),
        ("tail_power", 0.004),
        ("discordance", 0.01),
        ("early_rr", 0.01),
        ("late_rr", 0.01),
        ("neighbor_delta", 0.01),
    ):
        for sign in (-1, 1):
            values = d[key] + sign * step
            changes = {key: values}
            if key in ("early_rr", "late_rr"):
                changes.update(rr_sum=d["rr_sum"] + sign * step)
            yield f"{key}_{sign:+d}", dict(d, **changes)


def policy(grid, peaks, x, ok, frozen):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if len(p) != len(pred) or (np.diff(p) <= 0).any() or not np.array_equal(peaks, p[ids]):
        raise ValueError("Invalid timeline or residual calls")
    limits = np.asarray(frozen["limits"])
    if limits.shape != (3,) or not np.isfinite(limits).all() or tuple(frozen["routes"]) != ROUTES:
        raise ValueError("Invalid calibrated routes")
    d = transfer(x, ok, frozen["model"])
    gates, scores = evidence(d)
    route = np.argmax(np.where(gates, scores - limits, -np.inf), axis=1)
    grids = {"previous": grid}

    def add(name, data, cut=limits):
        gate, score = evidence(data)
        out = pred.copy()
        out[ids[(gate & (score > cut)).any(axis=1)]] = 2
        grids[name] = (p, out)

    neutral = np.full(len(ids), 0.5)
    add("neutral", dict(d, shape_floor=neutral, joint_floor=neutral))
    add("mean", dict(d, shape_floor=d["shape_mean"], joint_floor=d["joint_mean"]))
    add("strict", d, limits + 0.025)
    add("adaptive", d)
    return grids, dict(
        d,
        eligible=gates.any(axis=1),
        route=route,
        score=scores[np.arange(len(ids)), route],
        limit=limits[route],
    )
