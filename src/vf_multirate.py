"""Offline multi-resolution V/F training on detector-centered beat windows."""

import numpy as np
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.nn import functional as F

from src.vf_sequence import sample_weights
from src.vf_contrast import mine

RATES = (360, 250, 180, 128)
WIDTH = 22


def degrade(beats, rate):
    """Anti-alias before thinning, then match the linear interpolation used by the detector."""
    if rate not in RATES:
        raise ValueError("Unsupported training rate")
    if rate == 360:
        return beats
    down = resample_poly(beats, rate, 360, axis=1, padtype="line")
    t = np.arange(beats.shape[1]) * rate / 360
    # Hold the last sample if the reduced grid ends short of the original endpoint.
    t = np.minimum(t, down.shape[1] - 1)
    left = t.astype(int)
    return (
        down[:, left] + (down[:, np.minimum(left + 1, down.shape[1] - 1)] - down[:, left]) * (t - left)
    ).astype(np.float32)


def recording(beats, rr, rate):
    """Rebuild the template after resampling. Use only a single unlabeled recording."""
    b = np.asarray(beats, np.float32)
    if b.shape != (len(rr), 200) or rr.shape != (len(rr), 14) or len(b) == 0:
        raise ValueError("Unaligned beat windows")
    if not np.isfinite(b).all() or not np.isfinite(rr).all():
        raise ValueError("Nonfinite input")
    q = degrade(b, rate)[:, 4:196].copy()
    q -= q.mean(1, keepdims=True)
    span = np.ptp(q, axis=1)
    scale = max(float(np.median(span)), 1e-6)
    q /= np.maximum(span[:, None], 0.1 * scale)
    typical = np.median(q, axis=0)
    if typical[np.argmax(abs(typical))] < 0:
        q = -q
        typical = -typical
    residual = q - typical
    core = q[:, 44:140]
    grad = np.diff(core, axis=1)

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=1))

    dist = rms(residual[:, 44:140])
    early = rr[:, 3] < 0.85
    if early.sum() < 5:
        early = np.ones(len(b), bool)
    alt = np.median(core[early & (dist >= np.quantile(dist[early], 0.75))], axis=0)
    x = np.column_stack(
        (
            rr,
            span / scale,
            dist,
            rms(core - alt),
            rms(grad),
            grad.max(1),
            grad.min(1),
            rms(residual[:, :44]),
            rms(residual[:, 140:]),
        )
    ).astype(np.float32)
    # Center at the same sample in each scale. Pool the wider window by two.
    w = np.stack((q, residual), axis=1)
    return np.concatenate([w[:, :, 44:140], w.reshape(len(b), 2, 96, 2).mean(-1)], axis=1), x


class MultiScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, 16, 7, 3, 3),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, 2, 2),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.AvgPool1d(4),
            nn.Flatten(),
        )
        self.encoder = nn.Sequential(
            nn.Linear(64 + WIDTH, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.10), nn.Linear(48, 24)
        )
        self.head = nn.Linear(24, 1)

    def forward(self, w, x):
        z = self.encoder(torch.cat((self.conv(w), x), 1))
        return self.head(z).flatten(), F.normalize(z, dim=1)


def alignment(z, y, domain):
    """Align the feature means and covariances of the two sources within each class."""
    losses = []
    for label in (0, 1):
        a, b = [z[(domain == k) & (y == label)] for k in (0, 1)]
        if min(len(a), len(b)) < 2:
            continue

        def moments(v):
            m = v.mean(0)
            r = v - m
            return m, r.T @ r / (len(v) - 1)

        u, s = moments(a)
        v, t = moments(b)
        losses.append((u - v).square().sum() + (s - t).square().sum())
    return torch.stack(losses).mean() if losses else z.sum() * 0


def restore(state):
    model = MultiScale()
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def score(net, w, x):
    net.eval()
    if not len(w):
        return np.empty(0, np.float32)
    return torch.cat(
        [net(a, b)[0].sigmoid() for a, b in zip(w.split(1024), x.split(1024), strict=True)]
    ).numpy()


def predict(model, state, w, x):
    return score(
        model, torch.as_tensor(w), ((torch.as_tensor(x) - state["mean"]) / state["std"]).clamp(-6, 6)
    )


def train(w, x, y, patients, domains, *, seed=42, multirate=True, dg=True, epochs=8):
    if (
        not np.isin(y, [2, 3]).all()
        or not np.isin(domains, [0, 1]).all()
        or len({len(v) for v in (w, x, y, patients, domains)}) != 1
    ):
        raise ValueError("Unaligned training population")
    torch.manual_seed(seed)
    net = MultiScale()
    x = torch.as_tensor(x)
    w = torch.as_tensor(w)
    stats = x if multirate else x[:, :1]
    mean = stats.mean((0, 1))
    std = stats.std((0, 1), unbiased=False).clamp(min=1e-4)
    x = ((x - mean) / std).clamp(-6, 6)
    yv = torch.tensor(y == 3, dtype=torch.float32)
    domain = torch.as_tensor(domains)
    base = sample_weights(y, patients)
    weights = base
    v = np.flatnonzero(y == 2)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    history = []
    for epoch in range(epochs):
        if epoch in (2, 5):
            prob = score(net, w[v, 0], x[v, 0])
            weights, _ = mine(y, base, prob)
        samples = torch.multinomial(torch.from_numpy(weights), 4096, replacement=True, generator=rng)
        net.train()
        losses = []
        for ids in samples.split(128):
            # Paired original and transformed views. Never mix labels or recordings.
            view = torch.randint(1, len(RATES), (len(ids),))
            if not multirate:
                view.zero_()
            indices = ids.repeat(2)
            scales = torch.cat((torch.zeros_like(view), view))
            a = w[indices, scales]
            a = a * (0.9 + 0.2 * torch.rand(len(a), 1, 1)) + 0.012 * torch.randn_like(a)
            opt.zero_grad(set_to_none=True)
            logits, z = net(a, x[indices, scales])
            bce = F.binary_cross_entropy_with_logits(logits, yv[indices])
            p, q = logits.sigmoid().chunk(2)
            consistency = (p - q).square().mean()
            reg = alignment(z[: len(ids)], yv[ids], domain[ids]) if dg else bce.new_zeros(())
            loss = bce + 0.25 * reg + (0.75 * consistency if dg else 0)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append([bce.item(), reg.item(), consistency.item()])
        history.append(
            dict(zip(("bce", "alignment", "consistency"), np.mean(losses, axis=0).tolist(), strict=True))
        )
    return dict(
        model=net.state_dict(),
        mean=mean,
        std=std,
        seed=seed,
        multirate=multirate,
        dg=dg,
        history=history,
    )
