"""Offline prioritization within the frozen S review queue, without relabeling."""

import numpy as np

from src.s_review import FIELDS


def defer(x, queue, rule):
    """Keep repetitive early calls with variable pauses for a separate context review."""
    if (
        x.ndim != 2
        or x.shape[1] != len(FIELDS)
        or not np.isfinite(x).all()
        or queue.shape != (len(x),)
        or queue.dtype != bool
    ):
        raise ValueError("Invalid S queue or features")
    if set(rule) != {"neighbors", "coupling", "spread", "distance"} or not all(
        np.isfinite(v) and v > 0 for v in rule.values()
    ):
        raise ValueError("Invalid S context rule")
    f = dict(zip(FIELDS, x.T, strict=True))
    return (
        queue
        & (f["cycle"] > 0)
        & (f["nearby"] >= rule["neighbors"])
        & (f["median_coupling"] > 0)
        & (f["median_coupling"] <= rule["coupling"])
        & (f["pause_mad"] >= rule["spread"])
        & (f["median_control"] <= rule["distance"])
    )
