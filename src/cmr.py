"""Continuous ventricular evidence relative to patient-specific prototypes."""

import numpy as np
from src.cmr_features import FIELDS

ROUTES = ("concordant", "early", "attenuated", "distinct")


def blend(*margins):
    # Smooth minimum retains the contribution of every measurement.
    a = np.column_stack(margins).clip(-12, 5)
    return -np.log(np.exp(-a).mean(1))


def scores(x, ok):
    if x.shape != (len(ok), len(FIELDS)) or ok.shape != (len(x),) or ok.dtype != bool:
        raise ValueError("Invalid feature grid")
    valid = ok & np.isfinite(x).all(axis=1)
    d = dict(zip(FIELDS, np.where(valid[:, None], x, 0.0).T, strict=True))
    rr, late = d["coupling"], d["pause"]
    amp, qrs, energy = d["amp"], d["qrs"], d["energy_rel"]
    pre, post = d["pre_error"], d["post_error"]
    noise, scatter = d["noise"], d["scatter"]
    flank = np.minimum(d["prev_shape"], d["next_shape"])
    v, n, peer = d["v_affinity"], d["n_affinity"], d["peer_affinity"]
    vs, vt, vr = d["v_slope"], d["v_tail"], d["v_rhythm"]
    ps, pt, pr = d["peer_slope"], d["peer_tail"], d["peer_rhythm"]
    advantage = v - n
    support = d["v_support"]
    rhythm = blend(
        (0.9 - rr) / 0.08, (late - 1.08) / 0.12, (0.18 - d["deviation"]) / 0.08, (0.2 - scatter) / 0.08
    )
    concordant = blend(
        (v - 0.85) / 0.04,
        (vs - 0.90) / 0.05,
        (vt - 0.75) / 0.13,
        (vr - 0.50) / 0.18,
        (advantage - 0.01) / 0.04,
        (0.96 - d["slope"]) / 0.08,
        (flank - 0.94) / 0.03,
        (peer - 0.81) / 0.07,
        rhythm,
        (0.98 - energy) / 0.045,
        (0.90 - n) / 0.03,
        (0.18 - d["n_rhythm"]) / 0.1,
        (d["width"] - 52) / 8,
        (0.060 - pre) / 0.014,
        (0.95 - qrs) / 0.03,
        (0.016 - noise) / 0.006,
    )
    early = blend(
        (v - 0.85) / 0.04,
        (vs - 0.94) / 0.04,
        (vt - 0.90) / 0.06,
        (vr - 0.62) / 0.12,
        (peer - 0.85) / 0.04,
        (ps - 0.92) / 0.05,
        (pr - 0.60) / 0.15,
        (0.64 - rr) / 0.06,
        (d["prev_shape"] - 0.94) / 0.05,
        (qrs - 0.90) / 0.04,
        (vs - 0.965) / 0.015,
        (pre - 0.058) / 0.027,
        (d["width"] - 83) / 10,
        (1.0 - amp) / 0.12,
        (1.02 - energy) / 0.08,
        (0.03 - noise) / 0.01,
        (support - 3) / 3,
    )
    attenuated = blend(
        (0.60 - amp) / 0.07,
        (0.17 - post) / 0.04,
        (0.87 - n) / 0.04,
        (energy - 0.62) / 0.08,
        (0.93 - energy) / 0.12,
        (0.93 - d["slope"]) / 0.12,
        (peer - 0.78) / 0.06,
        (ps - 0.85) / 0.09,
        (pt - 0.80) / 0.11,
        (pr - 0.52) / 0.19,
        (flank - 0.94) / 0.04,
        (0.95 - qrs) / 0.07,
        (0.018 - noise) / 0.007,
        (0.12 - pre) / 0.05,
        (v - 0.60) / 0.12,
        rhythm,
        (post - 0.055) / 0.03,
    )
    distinct = blend(
        (0.89 - qrs) / 0.065,
        (support - 2) / 2,
        (d["v_fit"] - 0.91) / 0.06,
        (0.15 - d["n_rhythm"]) / 0.15,
        (v - 0.78) / 0.07,
        (advantage - 0.06) / 0.09,
        (vs - 0.85) / 0.1,
        (0.082 - pre) / 0.028,
        (flank - 0.955) / 0.023,
        (vr - 0.65) / 0.15,
        (0.026 - noise) / 0.012,
        (flank - 0.90) / 0.06,
        rhythm,
    )
    eligible = valid & (rr > 0.32) & (rr < 0.96) & (noise < 0.05) & (support > 0) & (d["n_support"] > 0)
    penalty = (
        12 * noise
        + 0.35 / np.sqrt(support.clip(1))
        + 2 * d["v_spread"]
        + 1.5 * d["variability"].clip(0, 0.15)
    )
    return eligible, np.column_stack([concordant, early, attenuated, distinct]), penalty


def policy(grid, peaks, x, ok, cfg):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if (
        p.ndim != 1
        or pred.shape != p.shape
        or (np.diff(p) <= 0).any()
        or not np.array_equal(peaks, p[ids])
        or len(x) != len(ids)
    ):
        raise ValueError("Invalid timeline or residual calls")
    limits = np.asarray(cfg["limits"], float)
    knots, values = [np.asarray(cfg[k], float) for k in ("knots", "values")]
    if (
        tuple(cfg["routes"]) != ROUTES
        or limits.shape != (len(ROUTES),)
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
        raise ValueError("Invalid calibration")
    eligible, raw, u = scores(x, ok)
    adjusted = raw - limits
    route = adjusted.argmax(1)
    margin = adjusted.max(1) - u
    confidence = np.interp(margin, knots, values)
    accepted = eligible & (margin > 0) & (confidence >= 0.90)
    after = pred.copy()
    after[ids[accepted]] = 2
    return (p, after), dict(
        eligible=eligible,
        route=route,
        score=raw[np.arange(len(ids)), route],
        uncertainty=u,
        margin=margin,
        confidence=confidence,
        active=accepted,
        unpenalized=eligible & (adjusted.max(1) > 0),
    )
