"""Offline pre-QRS shape descriptors, independent of labels and patient identifiers."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from src.s_specialist import context

P_NAMES = (
    "p_span",
    "p_rms",
    "p_slope",
    "p_turning",
    "p_peak_position",
    "p_half_height",
    "p_area",
    "p_corr",
    "p_error",
    "p_corr_shifted",
    "p_shift",
    "p_neighbor_error",
    "p_neighbor_corr",
    "p_error_ratio",
    "p_relative_span",
    "p_change_vs_qrs",
    "qrs_error",
    "qrs_corr",
    "qrs_neighbor_error",
    "qrs_slope",
    "qrs_asymmetry",
    "p_to_qrs_slope",
    "p_residual_rarity",
    "p_roughness",
)
RR_WIDTH = 42


def corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8)


def rms(x):
    return np.sqrt(np.mean(x * x, axis=1))


def recording(x, beats):
    """One recording, R at sample 90. No annotation-based template selection."""
    b = np.asarray(beats, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if b.shape != (len(x), 200) or not np.isfinite(b).all():
        raise ValueError("Invalid 360 Hz beat windows")
    timing = np.column_stack((x[:, 3:14], context(x)[:, :31]))
    scale = np.ptp(b[:, 60:120], axis=1)
    b = b / np.maximum(scale[:, None], max(1e-8, 0.2 * np.median(scale)))
    # Region ends 24 samples before the detector peak, excluding most QRS energy.
    raw = b[:, 2:66]
    p = uniform_filter1d(raw, size=5, axis=1)
    p -= np.linspace(0, 1, 64)[None, :] * (p[:, -4:].mean(1) - p[:, :4].mean(1))[:, None]
    p -= p.mean(axis=1, keepdims=True)
    q = b[:, 58:122]
    q = q - q.mean(axis=1, keepdims=True)
    anchor = (x[:, 3] > 0.9) & (x[:, 3] < 1.15) & (x[:, 68] > 0.9)
    if anchor.sum() < max(5, len(x) * 0.1):
        anchor = np.ones(len(x), dtype=bool)
    pt = np.median(p[anchor], axis=0, keepdims=True)
    qt = np.median(q[anchor], axis=0, keepdims=True)
    # Symmetric past/future neighbours never wrap into another record.
    idx = np.arange(len(x))[:, None] + np.array([-2, -1, 1, 2])
    idx = idx.clip(0, len(x) - 1)
    pn = np.median(p[idx], axis=1)
    qn = np.median(q[idx], axis=1)
    diff = p - pt
    pd = rms(diff)
    qd = rms(q - qt)
    shifted = np.stack([corr(p[:, 6:-6], pt[:, 6 + k : 58 + k]) for k in range(-6, 7, 2)], axis=1)
    dp = np.diff(p, axis=1)
    dq = np.diff(q, axis=1)
    height = np.max(abs(p), axis=1)
    span = np.ptp(p, axis=1)
    slope = np.max(abs(dp), axis=1)
    q_slope = np.max(abs(dq), axis=1)
    m = np.median(pd)
    shape = np.column_stack(
        [
            span,
            rms(p),
            slope,
            np.mean(abs(np.diff(dp, axis=1)), axis=1),
            np.argmax(abs(p), axis=1) / 63,
            (abs(p) > 0.5 * height[:, None]).mean(axis=1),
            abs(p).mean(axis=1),
            corr(p, pt),
            pd,
            shifted.max(1),
            (shifted.argmax(1) - 3) * 2,
            rms(p - pn),
            corr(p, pn),
            pd / (qd + 0.01),
            span / (np.median(span) + 0.01),
            corr(q, qt) - corr(p, pt),
            qd,
            corr(q, qt),
            rms(q - qn),
            q_slope,
            rms(q[:, :32]) / (rms(q[:, 32:]) + 0.01),
            slope / (q_slope + 0.01),
            (pd - m) / (np.median(abs(pd - m)) + 0.002),
            rms(np.diff(raw, axis=1)) / (rms(p) + 0.003),
        ]
    )
    wave = np.stack((p * 12, diff * 12, (p - pn) * 12, q * 3), axis=1)
    return np.column_stack((timing, shape)).astype("float32"), np.clip(wave, -6, 6).astype("float32")


def transform(x, b, rec):
    f = np.empty((len(x), RR_WIDTH + len(P_NAMES)), dtype=np.float32)
    wave = np.empty((len(x), 4, 64), dtype=np.float32)
    if len(b) != len(x) or len(rec) != len(x):
        raise ValueError("Mismatched recording arrays")
    for key in np.unique(rec):
        ids = np.flatnonzero(rec == key)
        f[ids], wave[ids] = recording(x[ids], b[ids])
    return f, wave
