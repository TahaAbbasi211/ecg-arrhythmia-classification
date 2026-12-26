"""Frozen research-only N to F changes, with limits per recording."""

import numpy as np

NAMES = ("cross", "replicate", "pooled", "mono")
CAP = 3


def limit(mask, score, groups=None):
    idx = np.flatnonzero(mask)
    ranked = idx[np.argsort(-score[idx], kind="stable")]
    chosen = np.zeros_like(mask)
    if groups is None:
        chosen[ranked[:CAP]] = True
    else:
        for key in np.unique(groups[ranked]):
            chosen[ranked[groups[ranked] == key][:CAP]] = True
    return chosen


def decisions(prior, quality, residual, density, scores, rule, fs, groups=None):
    cut, pool, delta, burden = rule
    if not np.isfinite(fs) or fs <= 0 or not all(0 <= v <= 1 for v in rule):
        raise ValueError("Invalid rule or sample rate")
    if prior.ndim != 1 or not np.isin(prior, [0, 1, 2, 3, 4, 6]).all() or quality.dtype != bool:
        raise ValueError("Invalid labels or quality mask")
    for a in [quality, residual, density, *(scores[k] for k in NAMES)]:
        if a.shape != prior.shape or not np.isfinite(a).all():
            raise ValueError("Missing or misaligned values")
    for k in NAMES:
        if np.any((scores[k] < 0) | (scores[k] > 1)):
            raise ValueError("Invalid output")
    low = np.minimum(scores["cross"], scores["replicate"])
    valid = (prior == 0) & quality & (fs >= 180)
    gated = valid & (residual >= delta) & (density >= burden)
    joint = (low >= cut) & (scores["pooled"] >= pool)
    out = {
        "fusion": limit(gated & joint, low, groups),
        "uncapped": gated & joint,
        "attention_only": limit(gated & (low >= cut), low, groups),
        "no_density": limit(valid & (residual >= delta) & joint, low, groups),
        "loose": valid & (low >= 0.9),
    }
    for k in NAMES:
        out[k] = limit(gated & (scores[k] >= cut), scores[k], groups)
    return out, low
