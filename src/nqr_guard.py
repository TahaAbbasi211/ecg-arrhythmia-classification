"""Require independent ventricular support for the narrow route."""

from src.nqr import ROUTES


def accepts(route, width_rel, near_v):
    if route not in ROUTES:
        raise ValueError("Invalid decision route")
    return route != "narrow" or (width_rel > 1.10 and near_v > 0.85)


def guarded(grids, d):
    import numpy as np

    p, before = grids["previous"]
    active = grids["strict"][1] != before
    out = before.copy()
    for i, j in enumerate(np.flatnonzero(before == 1)):
        if active[j] and accepts(ROUTES[d["route"][i]], d["width_rel"][i], d["near_v"][i]):
            out[j] = 2
    return p, out
