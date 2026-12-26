"""Episodic learning on patient-specific N, V and F support sets."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(278, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.12), nn.Linear(96, 32)
        )
        self.head = nn.Linear(32, 3)

    def forward(self, x):
        return F.normalize(self.body(x), dim=-1)


def pools(y, patients):
    if patients.shape != y.shape or y.ndim != 1:
        raise ValueError("Invalid patient alignment")
    result = {}
    for patient in np.unique(patients[y == 3]):
        group = patients == patient
        ids = [np.flatnonzero(group & (y == c)) for c in (0, 2, 3)]
        if min(map(len, ids)) >= 2:
            result[patient] = ids
    if not result:
        raise ValueError("No complete episodes")
    return result


def episode(groups, rng, k):
    """Sample once per pool before replacement padding. Never share a beat across roles."""
    support, query = [], []
    for ids in groups:
        n = min(k, len(ids) - 1)
        subset = rng.choice(ids, n + min(4, len(ids) - n), replace=False)
        s, q = subset[:n], subset[n:]
        support.append(np.resize(s, k))
        query.append(np.resize(q, 4))
    return np.concatenate([*support, *query])


def restore(state):
    net = Encoder()
    net.load_state_dict(state["model"])
    return net.eval()


@torch.inference_mode()
def embed(net, state, x):
    if x.shape != (len(x), 278) or not np.isfinite(x).all():
        raise ValueError("Invalid morphology input")
    if not len(x):
        return np.empty((0, 32), np.float32)
    return torch.cat(
        [
            net(((t - state["mean"]) / state["std"]).clamp(-6, 6))
            for t in torch.as_tensor(x, dtype=torch.float32).split(2048)
        ]
    ).numpy()


def train(x, y, patients, seed=42, meta=True, steps=400):
    if x.shape != (len(y), 278) or not np.isfinite(x).all():
        raise ValueError("Bad training features")
    groups = pools(y, patients)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Encoder()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
    t = torch.as_tensor(x, dtype=torch.float32)
    mean = t.mean(0)
    std = t.std(0, unbiased=False).clamp(min=1e-4)
    t = ((t - mean) / std).clamp(-6, 6)
    labels = torch.arange(3).repeat_interleave(4).repeat(8)
    history = []
    losses = []
    seen = np.zeros(len(keys), int)
    for i in range(steps):
        k = int(rng.choice([1, 3, 5]))
        ids = rng.choice(len(keys), 8, replace=len(keys) < 8)
        seen += np.bincount(ids, minlength=len(keys))
        batch = np.stack([episode(groups[keys[j]], rng, k) for j in ids])
        vals = t[batch]
        z = net(vals + 0.025 * torch.randn_like(vals))
        support = z[:, : 3 * k].reshape(8, 3, k, 32)
        prototypes = F.normalize(support.mean(2), dim=-1)
        query = z[:, 3 * k :]
        metric = 12 * (query @ prototypes.transpose(-2, -1))
        auxiliary = F.cross_entropy(12 * net.head(query.flatten(0, 1)), labels)
        loss = F.cross_entropy(metric.flatten(0, 1), labels) + 0.3 * auxiliary if meta else auxiliary
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if (i + 1) % 50 == 0:
            history.append(float(np.mean(losses[-50:])))
    return dict(model=net.state_dict(), mean=mean, std=std, seed=seed, meta=meta), dict(
        tasks=keys, episodes=seen, loss=history
    )
