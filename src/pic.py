"""Group-conditional ventricular verification after the extended CMR baseline."""

import numpy as np
from src.cmr_features import FIELDS
from src.pic_model import retrieve

from src.cmr import blend

GROUPS = ("amplified", "discordant", "recurrent", "other")


def scores(x, ok, transfer):
    d = dict(zip(FIELDS, np.where(np.isfinite(x), x, 0.0).T, strict=True))
    vn, vs, dn, ds, dv, adv, spread = transfer.T
    qrs, amp, energy, post, pre, noise, early, late, scatter, dev, echo, vm, nm, v, n, peer, vr = (
        d[f]
        for f in "qrs amp energy_rel post_error pre_error noise coupling pause scatter deviation echo matched_v matched_n v_affinity n_affinity peer_affinity v_rhythm".split()
    )
    flank = np.minimum(d["prev_shape"], d["next_shape"])
    stable = blend((flank - 0.93) / 0.04, (0.022 - noise) / 0.008, (0.26 - scatter) / 0.11)
    metric = (
        0.30 * np.tanh(adv / 0.18)
        + 0.14 * np.tanh((vs + 0.25) / 0.28)
        + 0.09 * np.tanh(vn / 0.25)
        - 0.5 * spread
    )
    # Positive margins represent agreement between rhythm, shape and retrieved examples.
    amplified = blend(
        (amp - 1.6) / 0.28,
        (energy - 0.99) / 0.07,
        (0.065 - pre) / 0.008,
        (post - 0.09) / 0.025,
        (0.026 - dev) / 0.014,
        (0.05 - scatter) / 0.02,
        (0.013 - noise) / 0.004,
        (peer - 0.8) / 0.06,
        (vr - 0.42) / 0.24,
        (v - 0.80) / 0.07,
        (flank - 0.95) / 0.03,
    )
    discordant = blend(
        (0.65 - abs(qrs)) / 0.16,
        (0.92 - amp) / 0.14,
        (d["v_fit"] - 0.79) / 0.075,
        (early - 0.5) / 0.08,
        (0.32 - post) / 0.07,
        (peer - 0.83) / 0.075,
        (0.85 - early) / 0.09,
        (late - 1.08) / 0.14,
        (flank - 0.955) / 0.03,
        (0.14 - pre) / 0.06,
        (0.9 - n) / 0.06,
        (energy - 0.75) / 0.14,
        (post - 0.11) / 0.028,
        (1.24 - energy) / 0.20,
        stable,
    )
    recurrent = blend(
        (0.905 - early) / 0.03,
        (late - 1.08) / 0.07,
        (0.18 - dev) / 0.07,
        (0.12 - scatter) / 0.05,
        (energy - 0.95) / 0.08,
        (echo - 25) / 20,
        (vm - 6) / 3,
        (nm - 6) / 8,
        (early - 0.78) / 0.05,
        (d["width"] - 40) / 8,
        (0.99 - amp) / 0.10,
        (peer - 0.87) / 0.04,
        (vr - 0.6) / 0.16,
        (0.055 - pre) / 0.013,
        (post - 0.035) / 0.02,
        (flank - 0.97) / 0.02,
        (1.18 - energy) / 0.10,
    )
    other = blend(
        (v - 0.8) / 0.07,
        (0.20 - d["n_rhythm"]) / 0.1,
        (0.075 - pre) / 0.02,
        (vm - 2) / 1.3,
        (0.10 - post) / 0.03,
        (v - n - 0.04) / 0.09,
        (0.87 - abs(qrs)) / 0.06,
        (1.05 - amp) / 0.12,
        (d["width"] - 50) / 12,
        (vr - 0.5) / 0.17,
        (late - 1.1) / 0.13,
        (d["v_fit"] - 0.91) / 0.06,
        (0.11 - pre) / 0.04,
        (flank - 0.96) / 0.02,
        (0.15 - scatter) / 0.08,
        stable,
    )
    group = np.select([amp > 1.45, (abs(qrs) < 0.65) & (echo < 20), echo >= 20], [0, 1, 2], default=3)
    signal = np.choose(group, [amplified, discordant, recurrent, other])
    valid = (
        ok
        & np.isfinite(x).all(1)
        & np.isfinite(transfer).all(1)
        & (early > 0.36)
        & (early < 0.96)
        & (late > 0.85)
        & (noise < 0.045)
        & (d["v_support"] > 0)
    )
    return valid, group, signal, metric


def policy(grid, peaks, x, ok, patient, cfg):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if (
        p.ndim != 1
        or pred.shape != p.shape
        or (np.diff(p) <= 0).any()
        or not np.array_equal(peaks, p[ids])
        or len(ids) != len(x)
        or len(patient) != len(ids)
    ):
        raise ValueError("Invalid timeline or residual calls")
    if len(np.unique(patient)) > 1:
        raise ValueError("Expected a single patient")
    limits = np.asarray(cfg["limits"], float)
    if tuple(cfg["groups"]) != GROUPS or limits.shape != (len(GROUPS),) or not np.isfinite(limits).all():
        raise ValueError("Invalid group calibration")
    t = retrieve(np.where(np.isfinite(x), x, 0.0), patient, cfg["model"])
    valid, group, local, metric = scores(x, ok, t)
    score = local + metric
    margin = score - limits[group]
    active = valid & (margin > 0)
    out = pred.copy()
    out[ids[active]] = 2
    return (p, out), dict(
        eligible=valid,
        group=group,
        local=local,
        metric=metric,
        margin=margin,
        active=active,
        strict=valid & (margin > 0.08),
        advantage=t[:, 5],
        dispersion=t[:, 6],
    )
