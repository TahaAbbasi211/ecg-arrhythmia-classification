"""Conservative offline S-to-V verification after PIC."""

import numpy as np
from src.cmr import blend
from src.cmr_features import FIELDS
from src.hbm_features import VIEWS
from src.hbm_calibration import apply

GROUPS = ("alternating", "broad", "rebound", "inverted")


def scores(x, ok, local):
    if (
        ok.shape != (len(x),)
        or ok.dtype != bool
        or x.shape != (len(x), len(FIELDS))
        or local.shape != (len(x), len(VIEWS))
    ):
        raise ValueError("Invalid feature grid")
    valid = ok & np.isfinite(x).all(axis=1) & np.isfinite(local).all(axis=1)
    f = dict(zip(FIELDS, np.where(valid[:, None], x, 0.0).T, strict=True))
    dv, dn, votes, rep, density, nv, nn = np.where(valid[:, None], local, 0.0).T
    amp, qrs, width, span, energy, early, late, noise, pre, post, scatter, vfit, vslope, tail = (
        f[n]
        for n in "amp qrs width width_rel energy_rel coupling pause noise pre_error post_error scatter v_fit v_slope v_tail".split()
    )
    flank = np.minimum(f["prev_shape"], f["next_shape"])
    valid &= (
        (nv >= 1)
        & (nn >= 1)
        & (early > 0.36)
        & (early < 0.95)
        & (late > 0.85)
        & (noise < 0.045)
        & (f["v_support"] > 0)
    )
    advantage = dn - dv
    alternating = blend(
        (votes - 2) / 0.8,
        (rep - 3) / 1.0,
        (density - 3) / 1.0,
        (0.76 - early) / 0.09,
        (late - 1.10) / 0.12,
        (0.8 - amp) / 0.15,
        (dn - 0.68) / 0.16,
        (advantage + 0.20) / 0.16,
        (1.28 - dv) / 0.24,
        (0.25 - f["deviation"]) / 0.1,
        (f["before"] - 1.10) / 0.16,
        (0.85 - f["after"]) / 0.12,
    )
    broad = blend(
        (0.66 - early) / 0.045,
        (qrs - 0.68) / 0.12,
        (f["matched_v"] - 2) / 3,
        (f["v_rhythm"] - 0.53) / 0.13,
        (f["v_affinity"] - f["n_affinity"] - 0.05) / 0.065,
        (0.55 - dv) / 0.13,
        (advantage - 0.10) / 0.12,
        (dn - 0.49) / 0.14,
        (span - 1.12) / 0.24,
        (energy - 1.1) / 0.12,
        (flank - 0.955) / 0.03,
        (0.94 - amp) / 0.14,
        (late - 1.06) / 0.11,
        (0.90 - early) / 0.13,
        (0.24 - scatter) / 0.11,
        (vfit - 0.92) / 0.05,
        (vslope - 0.88) / 0.07,
        (tail - 0.87) / 0.08,
        (0.060 - pre) / 0.02,
        (0.023 - noise) / 0.01,
        (0.975 - qrs) / 0.07,
    )
    # Penalize late coupling and reward close matches with a long following interval.
    broad += (
        0.32 * np.tanh((0.62 - early) / 0.045)
        + 0.22 * np.tanh((0.25 - dv) / 0.09)
        + 0.18 * np.tanh((late - 1.32) / 0.07)
    )
    rebound = blend(
        (abs(amp - 1) - 0.08) / 0.025,
        (vslope - 0.925) / 0.025,
        (f["before"] - 1.20) / 0.09,
        (0.12 - abs(f["after"] - 1)) / 0.06,
        (0.78 - early) / 0.055,
        (0.11 - abs(late - 1)) / 0.06,
        (width - 60) / 8,
        (0.985 - energy) / 0.045,
        (1 - span) / 0.09,
        (0.53 - dv) / 0.08,
        (advantage + 0.06) / 0.065,
        (dn - 0.38) / 0.08,
        (vfit - 0.96) / 0.02,
        (tail - 0.95) / 0.035,
        (flank - 0.96) / 0.025,
        (0.013 - noise) / 0.006,
        (0.032 - post) / 0.01,
        (0.032 - f["variability"]) / 0.014,
    )
    inverted = blend(
        (-0.25 - qrs) / 0.19,
        (0.34 - dv) / 0.10,
        (advantage - 0.04) / 0.09,
        (vfit - 0.92) / 0.04,
        (vslope - 0.90) / 0.05,
        (tail - 0.92) / 0.05,
        (f["matched_v"] - 4) / 4,
        (0.95 - amp) / 0.12,
        (late - 1) / 0.09,
        (0.17 - scatter) / 0.07,
        (0.055 - pre) / 0.02,
        (0.016 - noise) / 0.006,
    )
    return np.column_stack([alternating, broad, rebound, inverted]), valid


def policy(grid, peaks, x, ok, local, cfg):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if (
        p.ndim != 1
        or p.shape != pred.shape
        or (np.diff(p) <= 0).any()
        or not np.array_equal(peaks, p[ids])
        or len(x) != len(ids)
        or tuple(cfg["groups"]) != GROUPS
    ):
        raise ValueError("Invalid comparator or calibration")
    raw, valid = scores(x, ok, local)
    details = apply(raw, valid, cfg)
    out = pred.copy()
    out[ids[details["active"]]] = 2
    return (p, out), details
