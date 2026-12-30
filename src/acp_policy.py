"""Withhold a prior S only when coupling and regular pre-QRS morphology agree."""

import numpy as np


def timing_routes(a):
    measured = a["coverage"] >= 12
    n = int(measured.sum())
    if not n:
        return (np.zeros_like(measured),) * 3

    def median(field):
        return float(np.median(a[field][measured]))

    coupling = a["coupling"]
    center = median("coupling")
    spread = float(np.median(abs(coupling[measured] - center)))
    # A near-regular interval must also recur after pruning weak peaks.
    regular = (
        (coupling > 0.85)
        & (coupling < 1.15)
        & (a["short"] > 0.80)
        & (a["long"] > 0.80)
        & (a["nearby"] >= 3)
    )
    # A broad coupling distribution with frequent RR excursions can contain
    # a less premature tail. A tight, recurring coupling mode is protected.
    broad = n >= 12 and median("repeat") >= 0.18 and median("ratio") > 0.65 and spread > 0.01
    tail = (
        (coupling > max(0.72, center + spread))
        | (a["short"] > 0.73)
        | (a["long"] > 0.74)
        | (a["past"] > 0.75)
    )
    tail |= (a["ratio"] > 0.72) & (center > 0.66)
    borderline = broad & (coupling > 0.68) & tail
    # Require scatter in both the record and this neighborhood.
    unstable = n >= 6 and median("scatter") > 0.09 and median("nearby") < 2
    irregular = unstable & (a["scatter"] > 0.06) & (a["repeat"] > 0.18) & (a["nearby"] <= 2)
    usable = measured & (not bool(a["dense"]))
    return regular & usable, borderline & usable, irregular & usable


def policy(a):
    p, pred, query = a["p"], a["pred"], a["query"]
    if (
        p.shape != pred.shape
        or (np.diff(p) <= 0).any()
        or not np.array_equal(query, np.flatnonzero(pred == 1))
    ):
        raise ValueError("Inconsistent prior S timeline")
    regular, tail, irregular = timing_routes(a)
    timing = regular | tail | irregular
    shape = (
        a["valid"]
        & (a["members"] >= 12)
        & (a["compact"] > 0.80)
        & (a["similarity"] > 0.70)
        & (a["scale"] > 0.45)
        & (a["scale"] < 2.25)
    )
    local = (a["local"] >= 3) & (a["before"] + a["after"] >= 1)
    suppress = timing & shape & local

    def apply(mask):
        labels = pred.copy()
        labels[query[mask]] = 4
        return p, labels

    reason = np.select([regular, tail, irregular], ["regular", "tail", "irregular"], default="keep")
    return dict(
        previous=(p, pred),
        timing_only=apply(timing),
        cluster=apply(timing & shape),
        bilateral=apply(suppress & (a["before"] > 0) & (a["after"] > 0)),
        adaptive=apply(suppress),
    ), dict(suppress=suppress, reason=np.where(suppress, reason, "keep"))
