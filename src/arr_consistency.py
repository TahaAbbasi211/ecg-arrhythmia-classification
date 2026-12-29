"""Additional stability checks after the first patient-level precision audit."""

import numpy as np
from src.arr import FIELDS
from src.arr_policy import classify


def stable(labels, idx, x, cfg):
    original, s, n = classify(labels, idx, x, cfg)
    z = dict(zip(FIELDS, x.T, strict=True))
    steady = (
        (np.abs(z["previous"] - 1) < 0.20)
        & (np.abs(z["following"] - 1) < 0.20)
        & (z["post"] < 1.7)
        & (np.abs(z["pre_raw"] - z["pre"]) < 0.15)
        & (np.abs(z["post_raw"] - z["post"]) < 0.15)
    )
    # A narrowly supported extra S route for a longer return interval.
    prolonged = (
        (z["pre"] < 0.80)
        & (z["post"] > 1.10)
        & (z["sum"] > 2.05)
        & (z["template_support"] >= 12)
        & (z["scatter"] < 0.04)
        & (z["call_s"] == 1)
        & (s >= 0.90)
        & (n < 0.15)
        & (z["similarity"] > 0.99)
        & (z["local_similarity"] > 0.99)
        & (z["slope_similarity"] > 0.98)
    )
    first = original["full"]
    out = first.copy()
    out[idx[first[idx] == 1]] = 4
    out[idx[steady & ((first[idx] == 1) | prolonged)]] = 1
    return dict(first=first, stable=out), s, n
