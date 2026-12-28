"""Reusable two-lead ECG representation on the 360 Hz detector grid."""

import numpy as np
from src import portable, pipeline


def filtered(signal, fs, filter_fn):
    sos, _ = pipeline._load_sos()
    if signal.ndim != 2 or signal.shape[1] != 2:
        raise ValueError("Two simultaneous leads required")
    return np.column_stack(
        [filter_fn(sos, portable.to_360hz(portable.sanitize_signal(s, fs), fs)) for s in signal.T]
    )


def patches(z, p):
    """Two leads, each with a wide view and a detrended pre-QRS view."""
    if (
        p.ndim != 1
        or not np.issubdtype(p.dtype, np.integer)
        or (np.diff(p) <= 0).any()
        or (p < 0).any()
        or (p >= len(z)).any()
    ):
        raise ValueError("Invalid peak positions")
    padded = np.pad(z, ((104, 96), (0, 0)), mode="edge")
    views = []
    for offsets in (np.arange(-104, 88, 2), np.arange(-104, -8)):
        w = padded[p[:, None] + 104 + offsets].transpose(0, 2, 1)
        w -= np.linspace(0, 1, 96) * (w[:, :, -1:] - w[:, :, :1]) + w[:, :, :1]
        views.append(np.clip(w / np.maximum(np.sqrt((w * w).mean(-1, keepdims=True)), 1e-6), -5, 5))
    return np.stack(views, axis=2).astype("f")


def encode(w, model):
    if w.shape[1:] != (2, 2, 96) or not np.isfinite(w).all():
        raise ValueError("Invalid encoder input")
    h = w
    for layer in model["layers"]:
        h = np.tanh(h @ np.asarray(layer["w"], dtype="f").T + np.asarray(layer["b"], dtype="f"))
    return h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6)
