"""Multiscale two-lead waveform tokens for the residual S/V transformer."""

import numpy as np
from src.ecg_encoder import filtered, patches

TOKENS = 3
SAMPLES = 96


def windows(signal, fs, p, idx, filter_fn):
    if (
        p.ndim != 1
        or idx.ndim != 1
        or not np.issubdtype(idx.dtype, np.integer)
        or (np.diff(idx) <= 0).any()
        or (idx < 0).any()
        or (idx >= len(p)).any()
    ):
        raise ValueError("Invalid transformer peak grid")
    if len(idx) == 0:
        return np.empty((0, TOKENS, 2, SAMPLES), np.float32)
    z = filtered(signal, fs, filter_fn)
    t = p[idx]
    short = patches(z, t).transpose(0, 2, 1, 3)
    # A wider rhythm view uses antialiased blocks at an effective 45 Hz.
    pad = np.pad(z, ((384, 384), (0, 0)), mode="edge")
    w = pad[t[:, None] + np.arange(768)].reshape(len(t), 96, 8, 2).mean(2).transpose(0, 2, 1)
    w -= np.median(w, axis=-1, keepdims=True)
    w = np.clip(w / np.maximum(np.sqrt((w * w).mean(-1, keepdims=True)), 1e-6), -5, 5)
    result = np.concatenate((short, w[:, None]), axis=1).astype("f")
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite waveform")
    return result
