"""Evaluate complementary continuous scores for inverted and reduced-amplitude beats."""

import numpy as np
from src.cmr import blend, FIELDS, scores, policy

EXTRA = ("inverted", "reduced")


def additional(x, ok):
    valid, _, u = scores(x, ok)
    features = dict(zip(FIELDS, np.where(valid[:, None], x, 0.0).T, strict=True))
    (
        qrs,
        slope,
        energy_rel,
        width,
        amp,
        pre_error,
        post_error,
        noise,
        coupling,
        pause,
        v_fit,
        v_affinity,
        n_affinity,
        peer_affinity,
    ) = (
        features[n]
        for n in "qrs slope energy_rel width amp pre_error post_error noise coupling pause v_fit v_affinity n_affinity peer_affinity".split()
    )
    flank = np.minimum(features["prev_shape"], features["next_shape"])
    a = (
        blend(
            (-0.1 - qrs) / 0.17,
            (energy_rel - 1.10) / 0.18,
            (0.4 - slope) / 0.20,
            (0.87 - amp) / 0.15,
            (v_fit - 0.88) / 0.07,
            (v_affinity - 0.70) / 0.09,
            (peer_affinity - 0.8) / 0.07,
            (flank - 0.94) / 0.03,
            (0.85 - coupling) / 0.12,
            (pause - 1) / 0.14,
            (0.11 - pre_error) / 0.04,
            (0.02 - noise) / 0.008,
            (0.8 - n_affinity) / 0.12,
        )
        - u
    )
    b = (
        blend(
            (0.95 - qrs) / 0.04,
            (energy_rel - 1.08) / 0.10,
            (0.87 - amp) / 0.12,
            (v_fit - 0.94) / 0.04,
            (v_affinity - 0.83) / 0.06,
            (peer_affinity - 0.8) / 0.07,
            (flank - 0.97) / 0.02,
            (0.83 - coupling) / 0.09,
            (pause - 1.02) / 0.14,
            (0.06 - pre_error) / 0.02,
            (0.016 - noise) / 0.006,
            (0.32 - features["n_rhythm"]) / 0.17,
            (0.052 - post_error) / 0.019,
            (1.38 - energy_rel) / 0.12,
            (width - 60) / 12,
        )
        - u
    )
    return valid, np.column_stack([a, b])


def extend(grid, peaks, x, ok, cfg, extra):
    (p, before), prior = policy(grid, peaks, x, ok, cfg)
    knots, values, limits = [np.asarray(extra[key], float) for key in ("knots", "values", "limits")]
    if (
        tuple(extra["routes"]) != EXTRA
        or limits.shape != (2,)
        or not np.isfinite(limits).all()
        or knots.ndim != 1
        or knots.shape != values.shape
        or len(knots) < 2
        or not np.isfinite(knots).all()
        or not np.isfinite(values).all()
        or (np.diff(knots) <= 0).any()
        or (np.diff(values) < 0).any()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("Invalid extension")
    valid, z = additional(x, ok)
    margin = z - extra["limits"]
    route = margin.argmax(1)
    best = margin.max(1)
    confidence = np.interp(best, extra["knots"], extra["values"])
    accepted = valid & ~prior["active"] & (best > 0) & (confidence >= 0.90)
    after = before.copy()
    after[np.flatnonzero(grid[1] == 1)[accepted]] = 2
    return (p, after), dict(active=accepted, margin=best, route=route, confidence=confidence)
