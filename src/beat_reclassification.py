"""Offline, patient-local morphology evidence on the protected 360 Hz grid."""

import numpy as np
from src import portable, pipeline
from src.peak_validation import NAMES

FIELDS = (
    "anchors",
    "error",
    "slope_error",
    "spread",
    "prev",
    "next",
    "rr_mad",
    "normal_votes",
    "s_votes",
    "normal_fraction",
)


def centered(w):
    return w - w.mean(axis=-1, keepdims=True)


def relative_error(w, template):
    return np.linalg.norm(w - template, axis=-1) / np.maximum(np.linalg.norm(template, axis=-1), 1e-8)


def features(signal, fs, p, base, x, keep, filter_fn=portable.filtfilt):
    """Use only original calls as anchors. Never feed an updated label back into a template."""
    signal = np.asarray(signal, float)
    if (
        signal.ndim != 2
        or signal.shape[1] != 2
        or p.ndim != 1
        or p.shape != base.shape
        or p.shape != keep.shape
        or keep.dtype != bool
        or x.shape != (len(p), len(NAMES))
        or not np.isfinite(x).all()
        or not np.issubdtype(p.dtype, np.integer)
        or (np.diff(p) <= 0).any()
    ):
        raise ValueError("Invalid timeline or evidence")
    main, _ = pipeline._load_sos()
    leads = np.stack(
        [filter_fn(main, portable.to_360hz(portable.sanitize_signal(raw, fs), fs)) for raw in signal.T]
    )
    if (p < 90).any() or (p + 110 > leads.shape[1]).any():
        raise ValueError("Insufficient beat context")
    f = dict(zip(NAMES, x.T, strict=True))
    out = np.zeros((len(p), len(FIELDS)))
    good = (
        keep
        & (f["agreement"] == 1)
        & (f["before"] > 85)
        & (f["after"] > 85)
        & (np.maximum(f["a_square"], f["b_square"]) < 0.65)
    )
    anchors = np.flatnonzero(good & (base == 0))
    if len(anchors) < 12:
        return out
    step = np.arange(-36, 41, 2)
    bank = centered(leads[:, p[anchors, None] + step])
    shifts = np.arange(-6, 7, 2)
    for i in np.flatnonzero(good & (base == 2)):
        j = np.searchsorted(anchors, i)
        ids = np.arange(max(0, j - 16), min(len(anchors), j + 16))
        ids = ids[abs(p[anchors[ids]] - p[i]) <= 90 * 360]
        if len(ids) < 12 or not (anchors[ids[0]] < i < anchors[ids[-1]]):
            continue
        beats = bank[:, ids]
        template = np.median(beats, axis=1, keepdims=True)
        if np.min(np.linalg.norm(template, axis=2)) < 1e-6:
            continue
        # A common shift preserves inter-lead timing. Require both leads to match.
        candidates = centered(leads[:, p[i] + shifts[:, None] + step])
        errors = relative_error(candidates, template).max(axis=0)
        slopes = relative_error(np.diff(candidates), np.diff(template)).max(axis=0)
        k = np.argmin(errors + 0.5 * slopes)
        spread = np.median(relative_error(beats, template).max(axis=0))
        local = np.arange(max(i - 50, 0), min(i + 51, len(p)))
        local = local[(local != i) & keep[local] & (abs(p[local] - p[i]) <= 90 * 360)]
        rr = f["before"][local]
        scale = np.median(rr)
        if scale <= 0:
            continue
        # Estimate rhythm support from nearby N/S calls with similar coupling and pause.
        close = local[
            good[local]
            & (abs(rr - f["before"][i]) <= 0.075 * scale)
            & (abs(f["after"][local] - f["after"][i]) <= 0.12 * scale)
        ]
        out[i] = (
            len(ids),
            errors[k],
            slopes[k],
            spread,
            f["before"][i] / scale,
            f["after"][i] / scale,
            np.median(abs(rr - scale)) / scale,
            (base[close] == 0).sum(),
            (base[close] == 1).sum(),
            (base[local] == 0).mean(),
        )
    return out


def routes(z):
    """Separate normally timed, irregular and premature beats before risk calibration."""
    if z.ndim != 2 or z.shape[1] != len(FIELDS) or not np.isfinite(z).all() or (z < 0).any():
        raise ValueError("Invalid morphology evidence")
    count, error, slope, spread, prev, following, mad, n, s, fraction = z.T
    valid = (count >= 12) & (spread <= 0.45) & (following >= 0.55) & (following <= 1.65)
    normal = valid & (prev >= 0.92) & (prev <= 1.6) & (s == 0)
    irregular = (
        valid & (mad >= 0.16) & (fraction >= 0.8) & (n >= 1) & (s == 0) & (prev >= 0.65) & (prev < 0.92)
    )
    early = valid & (prev < 0.80) & (n == 0) & (s >= 1) & (following >= 0.75)
    return error + 0.5 * slope, {"normal": normal, "irregular": irregular, "early": early}


def reclassify(base, keep, z, limits):
    """Only override retained V calls with independently calibrated N or S evidence."""
    if base.ndim != 1 or base.shape != keep.shape or keep.dtype != bool or len(base) != len(z):
        raise ValueError("Unaligned decision grid")
    score, masks = routes(z)
    result = base.copy()
    for route, candidates in masks.items():
        if not 0 <= limits[route] <= 0.9:
            raise ValueError("Invalid risk limit")
        selected = keep & (base == 2) & candidates & (score < limits[route])
        result[selected] = 1 if route == "early" else 0
    return result
