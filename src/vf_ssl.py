"""Masked ECG pretraining and class-conditional patient adversarial learning (research only)."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.vf_sequence import sample_weights
from src.vf_multirate import WIDTH, recording
from src.vf_contrast import mine


def inputs(beats, features):
    """Single unlabeled record or long-term block, on the detector's 360 Hz grid."""
    w, x = recording(beats, features[:, :14], 360)
    return np.ascontiguousarray(w[:, 2:]), x


class Encoder(nn.Module):
    def __init__(self, tri=False):
        super().__init__()
        self.wave = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(48 + WIDTH, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(48, 24),
            nn.LayerNorm(24),
        )
        self.tri = tri
        self.head = nn.Linear(24, 3 if tri else 1)

    def forward(self, w, x):
        z = self.fuse(torch.cat([self.wave(w), x], 1))
        return (self.head(z) if self.tri else self.head(z).flatten()), z


def mask(w, rng):
    """Hide the same four of twelve time patches in both waveform channels."""
    index = torch.rand(len(w), 12, generator=rng).argsort(1)[:, :4]
    m = torch.zeros(len(w), 12, dtype=torch.bool).scatter_(1, index, True)
    m = m.repeat_interleave(8, dim=1)[:, None, :].expand_as(w)
    return w.masked_fill(m, 0), m


def pretrain(encoder, w, patients, seed, steps=400):
    """Patient-balanced masked reconstruction without beat labels or classifier outputs."""
    if len(w) != len(patients) or not len(w):
        raise ValueError("Invalid unlabeled population")
    decoder = nn.Sequential(nn.Linear(48, 96), nn.GELU(), nn.Linear(96, 192))
    opt = torch.optim.AdamW([*encoder.parameters(), *decoder.parameters()], lr=0.002)
    _, ix, n = np.unique(patients, return_inverse=True, return_counts=True)
    rng = torch.Generator().manual_seed(seed)
    ids = torch.multinomial(torch.from_numpy(1 / n[ix]), steps * 192, replacement=True, generator=rng)
    losses = []
    for j in ids.split(192):
        target = w[j]
        view, missing = mask(target, rng)
        view = view + 0.01 * torch.randn(view.shape, generator=rng) * (~missing)
        out = decoder(encoder(view)).reshape_as(target)
        loss = ((out - target).square() * missing).sum() / missing.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return dict(first=float(np.mean(losses[:25])), last=float(np.mean(losses[-25:])), steps=steps)


def reverse(z, weight):
    """Identity on the forward pass. Negate the scaled gradient to the representation."""
    return z.detach() + weight * (z.detach() - z)


def patient_loss(z, y, patient, adversary, strength, classes=2):
    # Separate identity heads prevent the classifier from exploiting different V/F prevalence.
    logits = adversary(reverse(z, strength)).reshape(len(z), classes, -1)
    return F.cross_entropy(logits[torch.arange(len(z)), y.long()], patient)


def cross_patient(z, y, identity):
    """Align representations within a beat class only across different patients."""
    z = F.normalize(z, dim=1)
    pairs = (y[:, None] == y[None, :]) & (identity[:, None] != identity[None, :])
    return ((1 - z @ z.T) * pairs).sum() / pairs.sum().clamp(min=1)


def restore(state):
    model = Encoder(state.get("tri", False))
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def encode(net, w, x):
    net.eval()
    if not len(w):
        return np.empty((0, 3) if net.tri else 0, np.float32), np.empty((0, 24), np.float32)
    rows = [net(a, b) for a, b in zip(w.split(1024), x.split(1024), strict=True)]
    p = torch.cat([r[0] for r in rows])
    return (p.softmax(1) if net.tri else p.sigmoid()).numpy(), torch.cat([r[1] for r in rows]).numpy()


def predict(model, state, w, x):
    return encode(
        model, torch.as_tensor(w), ((torch.as_tensor(x) - state["mean"]) / state["std"]).clamp(-6, 6)
    )


def train(
    w, x, y, patients, *, seed=42, ssl=True, invariant=True, epochs=10, steps=400, tri=False, align=False
):
    if w.shape != (len(y), 2, 96) or x.shape != (len(y), WIDTH) or patients.shape != y.shape:
        raise ValueError("Misaligned arrays")
    if not np.isfinite(w).all() or not np.isfinite(x).all():
        raise ValueError("Invalid inputs")
    torch.manual_seed(seed)
    net = Encoder(tri)
    w = torch.as_tensor(w)
    reconstruction = pretrain(net.wave, w, patients, seed, steps) if ssl else None
    use = y != 4 if tri else np.isin(y, [2, 3])
    w = w[use]
    x = torch.as_tensor(x[use])
    y, patients = y[use], patients[use]
    base = sample_weights(y, patients)
    classes = 3 if tri else 2
    if tri:
        other = ~np.isin(y, [2, 3])
        if not other.any():
            raise ValueError("Missing background examples")
        _, ix, n = np.unique(patients[other], return_inverse=True, return_counts=True)
        weights = n[ix] ** -0.5
        base *= 0.7
        base[other] = 0.3 * weights / weights.sum()
    names, ix = np.unique(patients, return_inverse=True)
    if len(names) < 2:
        raise ValueError("Multiple patients required")
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp(min=1e-4)
    x = ((x - mean) / std).clamp(-6, 6)
    identity = torch.as_tensor(ix, dtype=torch.long)
    target = torch.tensor(y == 3, dtype=torch.float32)
    if tri:
        target = torch.as_tensor(np.where(other, 2, y.astype(int) - 2), dtype=torch.long)
    torch.manual_seed(seed + 1)
    adversary = nn.Sequential(nn.Linear(24, 48), nn.GELU(), nn.Linear(48, classes * len(names)))
    opt = torch.optim.AdamW([*net.parameters(), *adversary.parameters()], lr=0.002)
    rng = torch.Generator().manual_seed(seed)
    weights = base
    v = np.flatnonzero(y == 2)
    history = []
    for epoch in range(epochs):
        if epoch in (3, 6):
            prob = encode(net, w[v], x[v])[0]
            weights, _ = mine(y, base, prob[:, 1] if tri else prob)
        ids = torch.multinomial(torch.from_numpy(weights), 4096, replacement=True, generator=rng)
        net.train()
        losses = []
        for j in ids.split(128):
            a = w[j] * (0.9 + 0.2 * torch.rand(len(j), 1, 1)) + 0.012 * torch.randn_like(w[j])
            p, z = net(a, x[j])
            bce = (
                F.cross_entropy(p, target[j])
                if tri
                else F.binary_cross_entropy_with_logits(p, target[j])
            )
            strength = 0.12 * min(1, (epoch + 1) / 5) if invariant else 0.0
            adv = patient_loss(z, target[j], identity[j], adversary, strength, classes)
            opt.zero_grad(set_to_none=True)
            penalty = cross_patient(z, target[j], identity[j]) if align else 0
            (bce + adv + 0.5 * penalty).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append((bce.item(), adv.item()))
        history.append(
            dict(
                zip(
                    ("ce" if tri else "bce", "patient_ce"), np.mean(losses, axis=0).tolist(), strict=True
                )
            )
        )
    return dict(
        model=net.state_dict(),
        mean=mean,
        std=std,
        seed=seed,
        ssl=ssl,
        invariant=invariant,
        reconstruction=reconstruction,
        tri=tri,
        align=align,
        history=history,
    )
