"""Offline N-to-F recovery with temporal attention over QRS morphology."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def inputs(beats, features):
    """Build 12 patches relative to one recording's usual QRS. No class scores or labels."""
    if beats.shape != (len(features), 200) or features.shape != (len(beats), 114) or not len(beats):
        raise ValueError("Invalid aligned windows")
    if not np.isfinite(beats).all() or not np.isfinite(features).all():
        raise ValueError("Invalid waveform or features")
    q = beats[:, 42:138].astype(np.float32)
    q -= q.mean(1, keepdims=True)
    span = np.ptp(q, axis=1)
    q /= np.maximum(span[:, None], max(1e-6, 0.1 * np.median(span)))
    ref = np.median(q, axis=0)
    if ref[np.argmax(abs(ref))] < 0:
        q, ref = -q, -ref
    r = q - ref
    g = np.diff(q, axis=1, prepend=q[:, :1])
    patch = (
        np.stack([q, r, g], axis=1)
        .reshape(len(q), 3, 12, 8)
        .transpose(0, 2, 1, 3)
        .reshape(len(q), 12, 24)
    )
    evidence = np.stack(
        [
            r.reshape(len(q), 12, 8).std(2),
            np.abs(r).reshape(len(q), 12, 8).mean(2),
            np.abs(g).reshape(len(q), 12, 8).mean(2),
        ],
        axis=2,
    )
    return np.concatenate([patch, evidence], axis=2), np.ascontiguousarray(
        features[:, :102], dtype=np.float32
    )


class Recovery(nn.Module):
    def __init__(self, attention=True):
        super().__init__()
        self.attention = attention
        self.patch = nn.Sequential(nn.Linear(27, 24), nn.GELU())
        self.position = nn.Parameter(torch.randn(12, 24) * 0.04)
        self.energy = nn.Linear(24, 1)
        self.context = nn.Sequential(nn.Linear(102, 64), nn.LayerNorm(64), nn.GELU())
        self.query = nn.Linear(64, 24)
        self.shared = nn.Sequential(nn.Linear(88, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.15))
        self.fusion = nn.Linear(48, 1)
        self.classes = nn.Linear(48, 5)
        self.geometry = nn.Linear(48, 3)

    def forward(self, w, x):
        p = self.patch(w) + self.position
        c = self.context(x)
        if self.attention:
            logits = self.energy(torch.tanh(p + self.query(c)[:, None])).squeeze(-1)
            weights = logits.softmax(1)
        else:
            weights = w.new_full((len(w), 12), 1 / 12)
        z = self.shared(torch.cat([c, (weights[:, :, None] * p).sum(1)], 1))
        return self.fusion(z).flatten(), self.classes(z), self.geometry(z), weights


def restore(state):
    model = Recovery(state["attention"])
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def score(net, w, x):
    net.eval()
    if not len(w):
        return np.empty((0, 2), np.float32)
    values = []
    for a, b in zip(w.split(1024), x.split(1024), strict=True):
        f, c, _, _ = net(a, b)
        values.append(torch.stack([f.sigmoid(), c.softmax(1)[:, 3]], 1))
    return torch.cat(values).numpy()


def predict(model, state, w, x):
    return score(
        model, torch.as_tensor(w), ((torch.as_tensor(x) - state["mean"]) / state["std"]).clamp(-6, 6)
    )


def weights(y, patients):
    if len(y) != len(patients) or not np.isin(y, range(5)).all():
        raise ValueError("Invalid targets")
    result = np.zeros(len(y))
    for k, mass in enumerate([0.52, 0.04, 0.16, 0.24, 0.04]):
        m = y == k
        if not m.any():
            raise ValueError("Missing class")
        _, ix, n = np.unique(patients[m], return_inverse=True, return_counts=True)
        s = n[ix] ** -0.5
        result[m] = mass * s / s.sum()
    return result


def train(w, x, y, patients, *, seed=42, attention=True, multitask=True, cost=True, epochs=10):
    if w.shape != (len(y), 12, 27) or x.shape != (len(y), 102) or not np.isin(y, [0, 1, 2, 3, 5]).all():
        raise ValueError("Invalid training population")
    torch.manual_seed(seed)
    net = Recovery(attention)
    x = torch.as_tensor(x)
    w = torch.as_tensor(w)
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp(min=1e-4)
    x = ((x - mean) / std).clamp(-6, 6)
    labels = np.where(y == 5, 4, y)
    base = weights(labels, patients)
    sampling = base
    normal = np.flatnonzero(labels == 0)
    target = torch.as_tensor(labels, dtype=torch.long)
    costs = torch.tensor([2.0, 1.0, 1.0, 3.0, 1.0]) if cost else torch.ones(5)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    history = []
    for epoch in range(epochs):
        if epoch in (3, 7):
            # Mine normal beats only from training. Retain half of the original N sampling mass.
            pool = normal[torch.randperm(len(normal), generator=gen)[:50000].numpy()]
            p = score(net, w[pool], x[pool])[:, 0]
            hard = pool[np.argsort(-p, kind="stable")[: max(1, len(pool) // 20)]]
            sampling = base.copy()
            sampling[normal] *= 0.5
            sampling[hard] += 0.26 * base[hard] / base[hard].sum()
        ids = torch.multinomial(torch.from_numpy(sampling), 6144, replacement=True, generator=gen)
        net.train()
        losses = []
        for j in ids.split(192):
            t = target[j]
            a = w[j] * (0.9 + 0.2 * torch.rand(len(j), 1, 1)) + 0.008 * torch.randn_like(w[j])
            f, c, g, _ = net(a, x[j])
            per = F.binary_cross_entropy_with_logits(f, (t == 3).float(), reduction="none")
            bce = (per * costs[t]).sum() / costs[t].sum()
            ce = F.cross_entropy(c, t)
            # Distances to two QRS templates and width in the existing feature bank.
            reg = F.smooth_l1_loss(g, x[j][:, [55, 56, 69]])
            loss = bce + 0.6 * ce + 0.2 * reg if multitask else bce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return dict(
        model=net.state_dict(),
        mean=mean,
        std=std,
        seed=seed,
        attention=attention,
        multitask=multitask,
        cost=cost,
        history=history,
    )
