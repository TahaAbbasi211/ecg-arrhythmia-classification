"""Offline residual S-to-V verification using patient-relative measurements."""

import numpy as np
from src.nqr_features import FIELDS

ROUTES = ("recurrent", "amplified", "supported", "isolated")
VIEWS = ("timing", "morphology", "recurrence", "quality")


def weakest(*margins):
    return np.minimum.reduce(margins)


def evidence(x, ok):
    """Return candidate masks, signed view margins and measurement uncertainty."""
    if x.shape != (len(ok), len(FIELDS)) or ok.shape != (len(x),) or ok.dtype != bool:
        raise ValueError("Invalid feature grid")
    valid = ok & np.isfinite(x).all(axis=1)
    d = dict(zip(FIELDS, np.where(valid[:, None], x, 0.0).T, strict=True))
    rr, late = d["coupling"], d["pause"]
    amp, qrs, energy = d["amp"], d["qrs"], d["energy_rel"]
    echo, support = d["echo"], d["near_v"]
    noise, scatter = d["noise"], d["scatter"]
    flank = np.minimum(d["prev_shape"], d["next_shape"])
    pre, post = d["pre_error"], d["post_error"]
    mad = d["variability"].clip(0, 0.12)
    # Ratios are measured against local regular beats. Tighten timing
    # when baseline RR is unstable and scale recurrence to anchor count.
    early = 0.90 - 0.6 * mad
    density = np.sqrt(d["regular"].clip(900, 6400) / 4000)
    good = valid & (rr > 0.35) & (rr < early) & (noise < 0.03) & (flank > 0.8) & (scatter < 0.48)
    recurring = (
        good
        & (echo >= 10 * density)
        & (qrs > 0.925)
        & (rr < early - 0.07)
        & (energy > 0.98)
        & (d["width"] < 65)
        & (d["v_rate"] > 0.003)
    )
    amplified = good & (amp > 1.45) & (late > 1.05) & (energy < 0.96) & (echo >= 1)
    supported = (
        good & (support > 0.93) & (d["matched_n"] == 0) & (late > 0.90) & (qrs < 0.90) & (amp < 1.5)
    )
    isolated = (
        good
        & (support > 0.86)
        & (echo < 6)
        & (d["near_n"] < 0.88)
        & (d["matched_n"] == 0)
        & (qrs < 0.95)
        & (late > 0.8)
    )
    candidates = np.column_stack([recurring, amplified, supported, isolated])
    # Each margin is in units of a small perturbation of that measurement.
    # A weak view cannot be hidden behind very strong evidence elsewhere.
    r = [
        weakest(
            (0.632 - rr) / 0.02, np.maximum(late - 1.18, 0.74 - late) / 0.05, (0.21 - scatter) / 0.035
        ),
        weakest(
            (0.105 - pre) / 0.02,
            (np.where(late < 1, 0.074, 0.095) - post) / 0.01,
            (qrs - 0.935) / 0.03,
            (energy - 1.02) / 0.05,
        ),
        (echo - 66 * density) / 10,
        weakest((0.013 - noise) / 0.003, (flank - 0.955) / 0.015),
    ]
    a = [
        weakest((late - 1.08) / 0.06, (0.3 - scatter) / 0.06),
        weakest((amp - 1.5) / 0.15, (energy - 0.68) / 0.05, (0.058 - post) / 0.009, (0.09 - pre) / 0.02),
        (support - 0.95) / 0.02,
        weakest((0.01 - noise) / 0.003, (flank - 0.89) / 0.04),
    ]
    s = [
        weakest((0.19 - scatter) / 0.04, (0.18 - d["deviation"]) / 0.05),
        weakest((0.096 - pre) / 0.02, (0.086 - post) / 0.015, (0.91 - qrs) / 0.04),
        weakest((support - 0.97) / 0.012, (d["matched_v"] - 1) / 2),
        weakest((0.016 - noise) / 0.003, (flank - 0.93) / 0.03),
    ]
    i = [
        weakest((0.14 - scatter) / 0.05, (late - 1.10) / 0.1, (0.2 - d["deviation"]) / 0.07),
        weakest((0.13 - pre) / 0.03, (0.96 - qrs) / 0.04),
        weakest((support - 0.92) / 0.035, (support - d["near_n"] - 0.10) / 0.07),
        weakest((0.018 - noise) / 0.004, (flank - 0.91) / 0.04),
    ]
    views = np.stack([np.column_stack(v) for v in (r, a, s, i)], axis=1)
    uncertainty = 0.1 + 3 * mad + 12 * noise.clip(0, 0.08) + 0.3 / np.sqrt(1 + echo.clip(0))
    return candidates, views, uncertainty


def policy(grid, peaks, x, ok, config):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if (
        len(pred) != len(p)
        or (np.diff(p) <= 0).any()
        or not np.array_equal(peaks, p[ids])
        or len(peaks) != len(x)
    ):
        raise ValueError("Invalid residual timeline")
    limits = np.asarray(config["limits"])
    if (
        tuple(config["routes"]) != ROUTES
        or limits.shape != (len(ROUTES),)
        or not np.isfinite(limits).all()
        or (limits < 0).any()
    ):
        raise ValueError("Invalid decision limits")
    candidate, views, u = evidence(x, ok)
    scores = views.min(axis=2) - u[:, None]
    margin = scores - limits
    route = np.argmax(np.where(candidate, margin, -np.inf), axis=1)
    active = (candidate & (margin > 0)).any(axis=1)
    out = pred.copy()
    out[ids[active]] = 2
    return (p, out), dict(
        candidate=candidate, views=views, uncertainty=u, route=route, active=active, margin=margin
    )
