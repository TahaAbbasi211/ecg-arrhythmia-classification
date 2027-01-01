"""Short-cycle and recurrent morphology verification after SPV."""

import numpy as np
from src.cmr import blend
from src.ncv_features import FIELDS

ROUTES = ("attenuated", "preserved", "paired", "recurrent")
MODES = ("adaptive", "fixed_scale", "single_beat")


def score(x, ok, mode="adaptive"):
    if (
        mode not in MODES
        or ok.shape != (len(x),)
        or ok.dtype != bool
        or x.shape != (len(ok), len(FIELDS))
    ):
        raise ValueError("Invalid feature grid")
    valid = ok & np.isfinite(x).all(1)
    f = dict(zip(FIELDS, np.where(valid[:, None], x, 0.0).T, strict=True))
    pre, post, noise, width, span, amp = (
        f["pre"],
        f["post"],
        f["noise"],
        f["width"],
        f["span"],
        f["relative_amp"],
    )
    early, late, phase = f["early"], f["following"], f["phase"]
    tempo = f["rr_scale"] if mode != "fixed_scale" else np.full(len(x), 0.06)
    z_early = (1 - early) / tempo.clip(0.025)
    z_late = (late - 1) / tempo.clip(0.025)
    prior, after = f["previous"], f["recovery"]
    drift = np.maximum(abs(prior - 1), abs(after - 1)) / tempo.clip(0.025)
    query = f["query"]
    valid &= (
        (early > 0.26)
        & (early < 0.85)
        & (late > 0.3)
        & (late < 1.6)
        & (noise < 0.045)
        & (f["rr"] > 0.4)
        & (f["rr"] < 1.8)
    )
    # Compare interval changes to the patient's normal variation and allow
    # a modest displacement of the first cycle after the candidate.
    rapid = blend((z_early - 4) / 4, (-z_late - 3) / 4, (7 - drift) / 3, (0.12 - tempo) / 0.045)
    short = blend(
        (0.17 - abs(phase - 1.07)) / 0.07,
        (0.65 - early) / 0.09,
        (0.78 - late) / 0.1,
        (early - 0.32) / 0.09,
        (late - 0.38) / 0.09,
        (0.13 - abs(prior - 1)) / 0.07,
        (0.22 - abs(after - 1)) / 0.09,
        rapid,
    )
    sides = np.minimum(f["one_before"], f["one_after"])
    outer = np.minimum(f["two_before"], f["two_after"])
    trace = blend(
        (sides - 0.935) / 0.03,
        (outer - 0.90) / 0.05,
        (sides - query - 0.02) / 0.055,
        (f["tail"] - 0.79) / 0.10,
        (f["shape_match"] - 0.88) / 0.05,
        (f["phase_match"] - 1) / 3,
    )
    repeat = blend(
        (f["v_match"] - 0.94) / 0.03,
        (f["v_count"] - 1) / 2,
        (f["context_match"] - 0.9) / 0.04,
        (f["matches"] - 3) / 4,
        (f["one_before"] - 0.94) / 0.03,
        (outer - 0.94) / 0.03,
    )
    common = () if mode == "single_beat" else (trace,)
    repeated = (
        ()
        if mode == "single_beat"
        else (
            repeat,
            (f["context_match"] - 0.925) / 0.025,
            (f["v_match"] - 0.96) / 0.018,
            (f["one_after"] - 0.78) / 0.12,
        )
    )
    attenuated = blend(
        short,
        (0.72 - amp) / 0.13,
        (amp - 0.28) / 0.09,
        (span - 1.1) / 0.23,
        (width - 57) / 10,
        (pre - 0.08) / 0.04,
        (0.14 - post) / 0.06,
        (0.035 - noise) / 0.012,
        (0.94 - query) / 0.06,
        (0.96 - after) / 0.06,
        (late - 0.50) / 0.08,
        *common,
    )
    preserved = blend(
        short,
        (0.23 - abs(amp - 1)) / 0.11,
        (pre - 0.05) / 0.035,
        (0.15 - pre) / 0.04,
        (post - 0.032) / 0.025,
        (0.12 - post) / 0.04,
        (0.03 - noise) / 0.01,
        (query - 0.74) / 0.085,
        (0.97 - query) / 0.04,
        (1.15 - span) / 0.22,
        (0.12 - abs(after - 1)) / 0.06,
        (z_early - 9) / 5,
        (-z_late - 7) / 4,
        *common,
    )
    paired = blend(
        short,
        (f["tail"] - 0.68) / 0.2,
        (amp - 0.91) / 0.11,
        (1.4 - amp) / 0.17,
        (0.09 - pre) / 0.04,
        (0.11 - post) / 0.04,
        (0.016 - noise) / 0.006,
        (0.94 - query) / 0.045,
        (query - 0.7) / 0.10,
        (0.68 - late) / 0.09,
        (-z_late - 6) / 4,
        *repeated,
    )
    # Longer post intervals require independent evidence of a recurrent V pattern.
    recurrent = blend(
        (f["tail"] - 0.86) / 0.07,
        (0.16 - abs(phase - 2)) / 0.075,
        (0.84 - early) / 0.08,
        (late - 1.12) / 0.12,
        (1.55 - late) / 0.12,
        (z_early - 2) / 2,
        (z_late - 2) / 2,
        (1.8 - drift) / 0.85,
        (amp - 0.87) / 0.12,
        (1.4 - amp) / 0.20,
        (width - 72) / 12,
        (span - 1.14) / 0.15,
        (0.09 - pre) / 0.04,
        (0.10 - post) / 0.04,
        (0.014 - noise) / 0.006,
        (0.955 - query) / 0.05,
        (query - 0.76) / 0.08,
        *repeated,
    )
    return np.column_stack([attenuated, preserved, paired, recurrent]), valid


def decide(raw, valid, limits):
    limits = np.asarray(limits, float)
    if limits.shape != (len(ROUTES),) or not np.isfinite(limits).all():
        raise ValueError("Invalid calibration")
    margins = raw - limits
    selected = margins.argmax(1)
    margin = margins.max(1)
    return dict(eligible=valid, route=selected, margin=margin, active=valid & (margin > 0))


def policy(grid, peaks, x, ok, cfg, mode="adaptive"):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if (
        p.ndim != 1
        or p.shape != pred.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
        or not np.array_equal(peaks, p[ids])
        or len(x) != len(ids)
        or tuple(cfg["routes"]) != ROUTES
    ):
        raise ValueError("Invalid timeline or calibration")
    info = decide(*score(x, ok, mode), cfg["limits"][mode])
    out = pred.copy()
    out[ids[info["active"]]] = 2
    return (p, out), info
