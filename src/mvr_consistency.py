"""Follow-up S veto near compensatory timing and a distinct sparse V route."""

import numpy as np
from src.mvr import FIELDS
from src.mvr_policy import gates, merge, limit
from src.mvr_scores import scores


def refine(x, prob):
    z = dict(zip(FIELDS, x.T, strict=True))
    s, v = prob["S"], prob["V"]
    candidate, ventricular = gates(x, prob)["morphology"]
    # A two-cycle sum alone can be ambiguous even with a normal-looking QRS.
    candidate &= ((np.abs(z["sum"] - 2) > 0.05) | (s > 0.90)) & (z["ventricular_shape"] < 0.95)
    uncommon = (
        (v > 0.72)
        & (z["call_v"] == 1)
        & (z["anchors"] >= 12)
        & (z["ventricular_support"] >= 2)
        & (z["pre"] < 0.75)
        & (z["post"] > 1.17)
        & (np.abs(z["sum"] - 2) < 0.15)
        & (z["stable_previous"] < 0.1)
        & (z["stable_following"] < 0.1)
        & (z["scatter"] < 0.10)
        & (z["normal_shape"] < 0.80)
        & (z["relative_slope"] < 0.8)
        & (z["relative_width"] > 1.6)
        & (
            ((z["amplitude_ratio"] < 0.55) & (z["relative_slope"] < 0.60) & (s < 0.04))
            | ((z["normal_shape"] < 0) & (s < 0.02))
        )
    )
    return limit(candidate, s, 24), limit(ventricular | uncommon, v, 96)


def evaluate(a, cfg):
    if len(a["x"]) != len(a["q"]):
        raise ValueError("Candidate count mismatch")
    prob = scores(a["x"], cfg)
    s, v = refine(a["x"], prob)
    return dict(refined=merge(a, s, v)), prob
