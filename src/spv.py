"""Short-pause S-to-V verification on a fixed, previously classified beat grid."""

import numpy as np
from src.cmr import blend
from src.spv_features import FIELDS

ROUTES = ("episode", "wide", "attenuated", "recurrent", "paired")


def score(x, ok):
    if ok.shape != (len(x),) or ok.dtype != bool or x.shape != (len(ok), len(FIELDS)):
        raise ValueError("Invalid feature grid")
    valid = ok & np.isfinite(x).all(axis=1)
    f = dict(zip(FIELDS, np.where(valid[:, None], x, 0.0).T, strict=True))
    (
        rate,
        early,
        pause,
        before,
        after,
        var,
        width,
        span,
        amp,
        shape,
        slope,
        pre,
        post,
        noise,
        left,
        right,
        support,
        peer,
        vfit,
        near,
    ) = (f[n] for n in FIELDS[1:21])
    # Allow a short following interval. A post-run pause belongs to the whole episode.
    valid &= (
        (early > 0.23)
        & (early < 0.74)
        & (pause > 0.25)
        & (pause < 1.65)
        & (noise < 0.045)
        & (rate > 0.45)
        & (rate < 1.9)
    )
    episode = blend(
        (f["run"] - 4) / 1.5,
        (0.63 - f["run_rate"]) / 0.09,
        (0.12 - f["run_cv"]) / 0.05,
        (f["run_width"] - 74) / 14,
        (f["run_span"] - 1.10) / 0.18,
        (f["run_amp_change"] - 0.28) / 0.2,
        (f["run_flank"] - 0.92) / 0.04,
        (f["run_exit"] - 1.06) / 0.15,
        (f["run_entry"] - 0.78) / 0.12,
        (0.07 - var) / 0.03,
        (0.99 - f["run_shape"]) / 0.04,
    )
    episode = np.where(f["run"] >= 4, episode, -12.0)
    flank = np.minimum(left, right)
    stable = blend(
        (0.26 - abs(before - 1)) / 0.10,
        (0.25 - abs(after - 1)) / 0.10,
        (flank - 0.93) / 0.04,
        (1.10 - pause) / 0.10,
        (pause - 0.63) / 0.13,
    )
    wide = blend(
        (before - 0.75) / 0.075,
        (post - 0.018) / 0.018,
        (vfit - 0.60) / 0.13,
        (width - 76) / 7,
        (1.14 - before) / 0.10,
        (1.15 - pause) / 0.08,
        (1.92 - span) / 0.20,
        (0.90 - amp) / 0.08,
        (0.78 - slope) / 0.10,
        (span - 1.2) / 0.18,
        (width - 72) / 12,
        (0.56 - early) / 0.09,
        (0.94 - amp) / 0.12,
        (0.87 - shape) / 0.18,
        (0.84 - slope) / 0.20,
        (0.10 - pre) / 0.04,
        (0.11 - post) / 0.045,
        (0.019 - noise) / 0.008,
        (peer - 0.94) / 0.03,
        (support - 2) / 4,
        (rate - 0.85) / 0.20,
        stable,
    )
    wide += 0.2 * np.tanh((width - 78) / 8) + 0.16 * np.tanh((1.06 - pause) / 0.10)
    attenuated = blend(
        (0.20 - slope) / 0.11,
        (0.57 - shape) / 0.10,
        (1.65 - span) / 0.14,
        (0.55 - amp) / 0.055,
        (post - 0.035) / 0.02,
        (0.19 - pre) / 0.06,
        (0.028 - noise) / 0.008,
        (0.65 - amp) / 0.10,
        (0.49 - early) / 0.075,
        (0.20 - abs(before - 1)) / 0.10,
        (0.20 - abs(after - 1)) / 0.10,
        (1.10 - pause) / 0.11,
        (pause - 0.67) / 0.13,
        (left - 0.94) / 0.035,
        (right - 0.91) / 0.05,
        (span - 0.98) / 0.25,
        (peer - 0.9) / 0.045,
        (support - 1) / 4,
        (0.11 - var) / 0.05,
        (rate - 0.96) / 0.18,
        (pre - 0.055) / 0.045,
        (0.035 - noise) / 0.016,
    )
    attenuated += (
        0.28 * np.tanh((0.52 - amp) / 0.06)
        + 0.18 * np.tanh((post - 0.045) / 0.025)
        + 0.25 * np.tanh((0.52 - shape) / 0.08)
        + 0.20 * np.tanh((pre - 0.10) / 0.045)
    )
    recurrent = blend(
        (0.59 - early) / 0.065,
        (pause - 0.58) / 0.13,
        (1.10 - pause) / 0.11,
        (0.82 - amp) / 0.13,
        (0.85 - shape) / 0.17,
        (0.73 - slope) / 0.22,
        (flank - 0.94) / 0.035,
        (0.16 - pre) / 0.06,
        (0.024 - noise) / 0.009,
        (vfit - 0.92) / 0.04,
        (peer - 0.96) / 0.02,
        (near - 4) / 5,
        (support - 10) / 15,
        (post - 0.04) / 0.035,
        stable,
    )
    # Two short intervals can also reflect an extra peak. Require independent
    # shape and repetition evidence before using a nearly preserved cycle.
    paired = blend(
        (0.65 - early) / 0.085,
        (0.68 - pause) / 0.10,
        (0.18 - abs(early + pause - 1)) / 0.10,
        (0.17 - abs(before - 1)) / 0.08,
        (0.2 - abs(after - 1)) / 0.10,
        (flank - 0.94) / 0.03,
        (span - 1.42) / 0.26,
        (width - 65) / 12,
        (vfit - 0.95) / 0.025,
        (peer - 0.96) / 0.02,
        (support - 5) / 6,
        (0.09 - pre) / 0.04,
        (0.016 - noise) / 0.008,
        (0.08 - var) / 0.035,
        (0.97 - shape) / 0.07,
        (0.90 - slope) / 0.13,
    )
    raw = np.column_stack([episode, wide, attenuated, recurrent, paired])
    return raw, valid


def decide(results, limits, mode):
    raw, valid = results[mode]
    margins = raw - limits[mode]
    primary = margins.max(1)
    if mode == "adaptive":
        # A strong unshifted match can only reinforce the same morphology route.
        original, usable = results["unaligned"]
        supported = np.minimum(original - limits["unaligned"], margins + 0.75)
        margins = np.where(usable[:, None], np.maximum(margins, supported), margins)
    route = margins.argmax(1)
    margin = margins.max(1)
    return dict(
        eligible=valid,
        route=route,
        margin=margin,
        active=valid & (margin > 0),
        aligned_only=valid & (primary > 0),
    )


MODES = ("adaptive", "unaligned", "global")


def policy(grid, peaks, views, cfg, mode="adaptive"):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if (
        p.ndim != 1
        or p.shape != pred.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
        or not np.array_equal(peaks, p[ids])
        or mode not in MODES
        or any(len(views[n][0]) != len(ids) for n in MODES)
    ):
        raise ValueError("Invalid residual timeline")
    limits = {n: np.asarray(cfg["limits"][n], float) for n in MODES}
    if tuple(cfg["routes"]) != ROUTES or any(
        a.shape != (len(ROUTES),) or not np.isfinite(a).all() for a in limits.values()
    ):
        raise ValueError("Invalid thresholds")
    info = decide({n: score(*views[n]) for n in MODES}, limits, mode)
    out = pred.copy()
    out[ids[info["active"]]] = 2
    return (p, out), info
