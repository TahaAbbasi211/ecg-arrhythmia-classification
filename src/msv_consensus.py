"""Confirm S across all RR reconstructions and reassess V after weak peaks."""

import numpy as np
from src.msv_policy import evaluate, merge, repaired, strong


def expansion(a):
    # Re-estimate the return interval after pruning weak secondary deflections.
    left = repaired(a, 0.42, 21)[-1]
    ix = np.flatnonzero(a["safe"] & (a["height"] > 0.42) & (a["band1"] > 1.8))
    right = np.zeros(len(left))
    right[ix[:-1]] = np.diff(a["q"][ix]) / 360
    fraction = left / np.maximum(left + right, 1e-6)
    shift = abs(a["center"] - left)
    gap = abs(a["mv"] - a["pv"])
    candidate = (
        strong(a)
        & a["available"]
        & (left > 0.35)
        & (left < 0.68)
        & (right > 0.61)
        & (fraction < 0.395)
        & (a["call"] == 2)
        & (a["steep"] < 0.93)
        & (a["corr"] < 0.82)
    )
    rare = (
        (a["support"] >= 2)
        & (a["mv"] > 0.70)
        & (a["pv"] > 0.60)
        & (a["ms"] < 0.04)
        & (gap < 0.23)
        & (a["height"] < 1.6)
        & (a["corr"] < 0.25)
        & (shift < 0.08)
        & (left >= 0.36)
        & (left < 0.6)
        & (a["band1"] > 4)
        & (fraction < 0.38)
    )
    tall = (
        (a["support"] >= 5)
        & (a["mv"] > 0.65)
        & (a["pv"] > 0.27)
        & (a["height"] > 2)
        & (a["corr"] < 0.25)
        & (a["steep"] < 0.75)
        & (a["post"] < 0.36)
        & (shift < 0.07)
        & (left > 0.36)
        & (fraction < 0.37)
    )
    broad = (
        (a["support"] >= 10)
        & (a["mv"] > 0.45)
        & (a["pv"] > 0.5)
        & (a["height"] < 1.35)
        & (a["steep"] < 0.64)
        & (gap < 0.3)
        & (shift < 0.06)
        & (a["band1"] > 4)
        & (fraction < 0.35)
        & (left < 0.6)
        & (a["corr"] < 0.45)
    )
    return candidate & (rare | tall | broad)


def consensus(a):
    grids, d = evaluate(a)
    out = dict(previous=grids["previous"], initial=grids["adaptive"])
    if not d:
        return dict(**out, adaptive=grids["previous"], preserve_s=grids["previous"]), {}
    v = d["v"] | expansion(a)
    s = d["s"] & (d["votes"] == 3) & (abs(a["steep"] - 1) < 0.10) & (a["height"] < 1.15) & ~v
    out.update(adaptive=merge(a, s, v), preserve_s=merge(a, s, v & ~d["override"]))
    return out, dict(d, s=s, v=v)
