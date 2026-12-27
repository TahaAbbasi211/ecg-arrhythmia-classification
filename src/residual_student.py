"""Offline within-record residuals and compact F students."""

import numpy as np
import torch
from torch import nn
from src.temporal_fusion import unit

MODES = ("distilled", "hard", "no_residual")
RAW = 48
WIDTH = RAW + 32 + 16 + 10


def design(values):
    """Compare QRS with a stable opposite-parity template and a local leave-one-out mean."""
    n = len(values)
    if values.shape != (n, 58) or not n or not np.isfinite(values).all():
        raise ValueError("Invalid timeline")
    wave = values[:, :32]
    rr = values[:, 35]
    deviation = np.zeros_like(wave)
    for parity in (0, 1):
        ids = np.arange(parity, n, 2)
        ref = np.arange(1 - parity, n, 2)
        if not len(ref):
            continue
        stable = ref[np.abs(rr[ref] - 1) < 0.12]
        ref = stable if len(stable) >= 8 else ref
        prototype = unit(np.median(wave[ref], axis=0))
        deviation[ids] = wave[ids] - prototype
    t = np.arange(n)
    prefix = np.vstack([np.zeros(32), np.cumsum(wave, axis=0, dtype=float)])
    lo, hi = np.maximum(t - 8, 0), np.minimum(t + 9, n)
    local = wave - (prefix[hi] - prefix[lo] - wave) / np.maximum(hi - lo - 1, 1)[:, None]
    if n == 1:
        local[:] = 0
    size = np.linalg.norm(deviation, axis=1)
    center = np.median(size)
    spread = max(0.02, np.median(np.abs(size - center)))
    stats = np.column_stack(
        [
            size,
            (size - center) / spread,
            np.linalg.norm(local, axis=1),
            (local * deviation).sum(1),
            np.abs(local).max(1),
            np.abs(deviation).max(1),
            *[np.linalg.norm(part, axis=1) for part in np.split(deviation, 4, axis=1)],
        ]
    )
    return np.column_stack([values[:, :RAW], deviation, local.reshape(n, 16, 2).mean(-1), stats]).astype(
        "f"
    )


def student():
    return nn.Sequential(
        nn.Linear(WIDTH, 48), nn.GELU(), nn.Dropout(0.12), nn.Linear(48, 16), nn.GELU(), nn.Linear(16, 1)
    )


def transform(x, mean, scale, mode):
    a = ((x - mean) / scale).clamp(-5, 5)
    if mode == "no_residual":
        a[:, RAW:] = 0
    return a


@torch.inference_mode()
def predict(net, x, mean, scale, mode):
    net.eval()
    return net(transform(x, mean, scale, mode)).flatten().sigmoid().numpy()
