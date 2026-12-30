"""Second-pass S recovery for isolated events under stable local rhythm."""

import numpy as np
from src.lpr_policy import policy as initial


def isolated(a):
    """Admit a changed or inverted pre-QRS window only with bilateral RR support."""
    return (
        (np.count_nonzero(a["baseline"] == 1) <= 8)
        & (a["baseline"] == 4)
        & (a["pred"] == 4)
        & (not bool(a["dense"]))
        & a["high"]
        & a["valid"]
        & (a["support"] >= 12)
        & (a["call"] == 1)
        & (a["ms"] > 0.80)
        & (a["mv"] < 0.02)
        & (a["pv"] < 0.06)
        & (abs(a["height"] - 1) < 0.25)
        & (abs(a["steep"] - 1) < 0.12)
        & (a["corr"] > 0.96)
        & (a["rr"] > 0.34)
        & (a["l"] > 0.45)
        & (a["l"] < 0.88)
        & (a["r"] > 1.04)
        & (a["r"] < 1.38)
        & (a["l"] + a["r"] < 2.20)
        & (abs(a["after"] - 1) < 0.10)
        & (abs(a["prev"] - 1) < 0.08)
        & (a["repeats"] == 0)
        & (a["mad"] < 0.035)
        & (a["recent"] > 0.4)
        & (abs(a["recent"] - a["future"]) < 0.07)
        & (a["agreement"] > 0.93)
        & (a["stability"] > 0.85)
        & (a["gain"] > 0.70)
        & (a["gain"] < 3)
        & (a["maximum"] < 0.75)
    )


def policy(a):
    grids, d = initial(a)
    p, pred = grids["adaptive"]
    extra = isolated(a) & (pred == 4)
    return dict(
        previous=grids["previous"], initial=(p, pred), adaptive=(p, np.where(extra, 1, pred))
    ), dict(d, recover=d["recover"] | extra, extra=extra)
