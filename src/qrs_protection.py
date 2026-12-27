"""Preserve repeated primary morphologies when corroboration on the other lead is weak."""

import numpy as np
from src.qrs_validation import COLUMNS, exclude


def protect(q):
    f = dict(zip(COLUMNS, q.T, strict=True))
    # A recurrent primary QRS at close to local energy can be a real
    # ectopic beat even when the second detector fails to fire.
    recurring = (np.maximum(f["shape_a"], f["template_a"]) >= 0.90) & (f["energy_a"] >= 0.8)
    # Allow another 50 ms for discordant timing on isolated candidates.
    close = f["residual"] <= 54 + 2 * f["jitter"]
    return recurring | close


def revised(e, q, rule):
    return exclude(e, rule) & ~protect(q)
