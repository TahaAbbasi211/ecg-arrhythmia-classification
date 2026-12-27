"""Offline multiscale attention for missed fusion beats. No patient labels at inference."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 58


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def prototypes(w, rr):
    """Estimate dominant and alternate morphology from the other half of the ECG."""
    n = len(w)
    result = np.zeros((n, 10), np.float32)
    for parity in (0, 1):
        ids = np.arange(parity, n, 2)
        ref = np.arange(1 - parity, n, 2)
        if not len(ids) or len(ref) < 5:
            continue
        stable = ref[np.abs(rr[ref] - 1) < 0.12]
        normal = unit(np.median(w[stable if len(stable) >= 5 else ref], axis=0))
        similarity = w[ref] @ normal
        low = ref[
            np.argsort(similarity + np.clip(rr[ref] - 0.9, -0.3, 0.3), kind="stable")[
                : max(3, len(ref) // 12)
            ]
        ]
        alternate = unit(np.median(w[low], axis=0))
        delta = alternate - normal
        z = w[ids]
        d = z - normal
        fraction = (d @ delta) / max(0.01, delta @ delta)
        residual = d - fraction[:, None] * delta
        result[ids] = np.column_stack(
            [
                z @ normal,
                z @ alternate,
                np.full(len(ids), normal @ alternate),
                fraction.clip(-1, 2),
                np.linalg.norm(residual, axis=1),
                np.linalg.norm(d, axis=1),
                *[np.linalg.norm(block, axis=1) for block in np.split(d, 4, axis=1)],
            ]
        )
    return result


def features(b, x):
    n = len(b)
    if (
        not n
        or b.shape != (n, 200)
        or x.shape != (n, 84)
        or not np.isfinite(b).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid timeline")
    wave = b[:, 42:138].astype(np.float32).reshape(n, 32, 3).mean(-1)
    w = unit(wave - wave.mean(1, keepdims=True))
    center = np.median(w, axis=0)
    if center[np.argmax(np.abs(center))] < 0:
        w = -w
    rr = x[:, 3].clip(0.2, 3.0)
    amp = np.ptp(wave, axis=1)
    slope = np.diff(w, axis=1)
    rhythm = np.column_stack(
        [
            x[:, :10],
            amp / max(1e-6, np.median(amp)),
            np.linalg.norm(slope, axis=1),
            np.abs(slope).max(1),
            (w * w).max(1),
            w.max(1),
            w.min(1),
        ]
    )
    return np.column_stack([w, rhythm, prototypes(w, rr)]).astype(np.float32)


def context(values, segment):
    """One shared center and four neighbors per scale. Clip at recording boundaries and never pool across them."""
    if values.shape != (len(segment), WIDTH) or not len(segment):
        raise ValueError("Misaligned windows")
    scales = []
    idx = []
    start = np.r_[0, np.flatnonzero(segment[1:] != segment[:-1]) + 1]
    for width in (1, 5, 21):
        windows = []
        for lo, hi in zip(start, np.r_[start[1:], len(segment)], strict=True):
            block = values[lo:hi]
            prefix = np.vstack([np.zeros(WIDTH), np.cumsum(block, axis=0, dtype=float)])
            t = np.arange(len(block))
            left = np.maximum(0, t - width // 2)
            right = np.minimum(len(block), t + width // 2 + 1)
            windows.append(((prefix[right] - prefix[left]) / (right - left)[:, None]).astype("f"))
            if width == 1:
                idx.append(
                    np.clip(
                        lo + t[:, None] + np.array([0, -1, 1, -2, 2, -5, 5, -10, 10, -21, 21, -42, 42]),
                        lo,
                        hi - 1,
                    )
                )
        scales.append(np.vstack(windows))
    index = np.vstack(idx)
    # The central beat is shared. Context tokens use progressively wider pooled windows.
    index[:, 5:9] += len(segment)
    index[:, 9:] += 2 * len(segment)
    return torch.from_numpy(np.vstack(scales)), torch.from_numpy(index.astype(np.int64))


class Transformer(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.project = nn.Linear(WIDTH, 32)
        self.position = nn.Parameter(torch.randn(1, 13, 32) * 0.08)
        self.attention = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=0.12, batch_first=True, activation="gelu"
        )
        self.output = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 5))

    def forward(self, t):
        if self.mode == "single":
            t = t[:, :5]
        if self.mode == "no_proto":
            t = F.pad(t[:, :, :-10], (0, 10))
        z = self.project(t)
        h = self.attention(z + self.position[:, : z.shape[1]])
        return self.output(torch.cat([h[:, 0], z[:, 0]], 1))


def balanced_focal(logits, labels, counts, beta=0.999, gamma=2.0):
    if (counts <= 0).any():
        raise ValueError("Empty training class")
    weights = (1 - beta) / (1 - beta ** counts.float())
    weights = weights / weights.mean()
    ce = F.cross_entropy(logits, labels, reduction="none")
    w = weights[labels]
    return (w * (1 - (-ce).exp()) ** gamma * ce).sum() / w.sum()


@torch.inference_mode()
def predict(net, cache, ids, mean, scale):
    pool, windows = cache
    out = []
    net.eval()
    for block in torch.as_tensor(ids).split(512):
        t = ((pool[windows[block]] - mean) / scale).clamp(-5, 5)
        out.append(net(t).softmax(1)[:, 3].numpy())
    return np.concatenate(out)
