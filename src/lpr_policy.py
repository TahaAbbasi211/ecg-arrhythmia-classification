"""Local selective S policy with fixed peak times and protected N, V and F calls."""

import numpy as np


def policy(a):
    p, old = a["p"], a["baseline"]
    if p.shape != old.shape or (np.diff(p) <= 0).any():
        raise ValueError("Invalid timeline")
    s = old == 1
    measured = s & (a["rr"] > 0) & (a["ratio"] > 0) & (a["ratio"] < 1)
    repeated = bool(
        measured.sum() >= 12
        and np.median(a["ratio"][measured]) > 0.64
        and np.median(a["repeats"][measured]) >= 2
    )
    recent, future = a["recent"], a["future"]
    # A repaired rhythm can contradict the original short-interval decision.
    regular = (recent > 0.90) & (future > 0.90) & (a["l"] > 0.90)

    # Discount borderline prematurity only in a recurring short-long rhythm.
    def borderline(margin):
        return (
            repeated
            & (future > 0.72)
            & ((recent > 0.80 + margin) | ((a["repeats"] >= 4) & (recent > 0.76 + margin)))
        )

    eligible = s & (not bool(a["dense"]))
    measured_wave = a["valid"] & (a["support"] >= 12)
    stable = measured_wave & (a["agreement"] > 0.80) & (a["stability"] > 0.80)
    similar = (a["minimum"] > 0.45) & (a["gain"] > 0.5) & (a["gain"] < 2.0)
    veto = eligible & stable & similar
    suppress = veto & (regular | borderline(0))
    # Do not reverse earlier abstentions. Retain all other classified decisions.
    candidate = (
        (old == 4)
        & (a["pred"] == 4)
        & (not bool(a["dense"]))
        & a["high"]
        & (a["call"] == 1)
        & (a["ms"] > 0.75)
        & (a["mv"] < 0.01)
        & (a["pv"] < 0.05)
        & (abs(a["height"] - 1) < 0.25)
        & (abs(a["steep"] - 1) < 0.12)
        & (a["corr"] > 0.93)
        & (a["rr"] > 0.34)
        & (a["l"] > 0.4)
        & (a["l"] < 0.83)
        & (a["r"] > 1.10)
        & (a["r"] < 1.38)
        & (a["l"] + a["r"] < 2.10)
        & (abs(a["after"] - 1) < 0.10)
        & (a["mad"] < 0.06)
    )
    changed = (
        measured_wave
        & (a["agreement"] > 0.95)
        & (a["stability"] > 0.85)
        & (a["gain"] > 0.60)
        & (a["gain"] < 1.25)
        & (a["minimum"] > 0)
        & (a["maximum"] < 0.55)
    )
    recover = candidate & changed

    def apply(drop, add):
        return p, np.where(drop, 4, np.where(add, 1, old))

    grids = dict(
        previous=(p, old),
        rhythm_only=apply(eligible & (regular | borderline(0)), candidate),
        strict=apply(
            veto & (regular | borderline(0.02)),
            recover & (a["maximum"] < 0.50) & (a["stability"] > 0.90),
        ),
        adaptive=apply(suppress, recover),
    )
    return grids, dict(suppress=suppress, recover=recover, repeated=repeated, regular=suppress & regular)
