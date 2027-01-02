"""Offline S review thresholds conditional on recording-level RR variability."""

import numpy as np


def recording_scale(owner, rr_scale):
    """Use one median per recording. A zero is the NCV missing-feature sentinel."""
    if (
        owner.ndim != 1
        or owner.shape != rr_scale.shape
        or not np.isfinite(rr_scale).all()
        or (rr_scale < 0).any()
    ):
        raise ValueError("Invalid RR scale or recording IDs")
    result = np.zeros(len(owner))
    valid = rr_scale > 0
    for key in np.unique(owner[valid]):
        rows = (owner == key) & valid
        result[rows] = np.median(rr_scale[rows])
    return result


def boundaries(owner, scale):
    """Training patients each contribute once, independently of call count."""
    if (
        owner.ndim != 1
        or owner.shape != scale.shape
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Expected positive recording medians")
    _, first, inverse = np.unique(owner, return_index=True, return_inverse=True)
    values = scale[first]
    if len(values) < 3 or not np.array_equal(scale, values[inverse]):
        raise ValueError("Expected one median per training patient")
    return np.quantile(values, [1 / 3, 2 / 3])


def bands(scale, edges):
    """Ties stay in the lower band. Missing evidence is never assigned a threshold."""
    if (
        scale.ndim != 1
        or edges.shape != (2,)
        or not np.isfinite(edges).all()
        or edges[0] <= 0
        or edges[1] < edges[0]
        or not np.isfinite(scale).all()
        or (scale < 0).any()
    ):
        raise ValueError("Invalid variability bands")
    return np.where(scale > 0, np.searchsorted(edges, scale, side="left"), -1)


def conservative_limit(scores, refs):
    """Flag strictly below the smaller 0.5% order statistic across both tolerances."""
    if scores.ndim != 1 or refs.shape != (len(scores), 2) or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration inputs")
    limits = []
    for labels in refs.T:
        true = np.sort(scores[labels == "S"])
        if not len(true):
            return None
        limits.append(true[len(true) // 200])
    return float(min(limits))


def calibrate(scores, refs, owner, band, ceiling):
    """Keep the original global ceiling. Abstain in bands with fewer than five S donors."""
    if (
        scores.ndim != 1
        or refs.shape != (len(scores), 2)
        or owner.shape != scores.shape
        or band.shape != scores.shape
        or not np.isin(band, [0, 1, 2]).all()
        or not np.isfinite(ceiling)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid calibration group")
    limits = []
    for i in range(3):
        here = band == i
        patients = min(len(np.unique(owner[here & (y == "S")])) for y in refs.T)
        limit = conservative_limit(scores[here], refs[here])
        limits.append(min(ceiling, limit) if patients >= 5 and limit is not None else None)
    return limits


def margin(scores, band, limits):
    """Negative margins flag a call. Positive infinity preserves abstentions."""
    if (
        scores.ndim != 1
        or scores.shape != band.shape
        or not np.isfinite(scores).all()
        or not np.isin(band, [-1, 0, 1, 2]).all()
        or len(limits) != 3
        or any(v is not None and not np.isfinite(v) for v in limits)
    ):
        raise ValueError("Invalid review inputs")
    out = np.full(len(scores), np.inf)
    for i, limit in enumerate(limits):
        if limit is not None:
            out[band == i] = scores[band == i] - limit
    return out
