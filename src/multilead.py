"""Synchronized dual-lead QRS encoding and bidirectional attention for offline ECG research."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.f_recall import weights
from src.fusion import qrs_features

MODES = ("cross", "pooled", "mono")


def patches(b):
    q = b[:, 42:138].astype(np.float32)
    q -= q.mean(1, keepdims=True)
    amplitude = np.ptp(q, axis=1)
    q /= np.maximum(amplitude[:, None], max(1e-6, 0.1 * np.median(amplitude)))
    ref = np.median(q, axis=0)
    if ref[np.argmax(abs(ref))] < 0:
        q, ref = -q, -ref
    r = q - ref
    return np.concatenate([t.reshape(-1, 8, 12) for t in (q, r)], axis=2)


def inputs(first, second, features):
    """Use the same detector indices and rhythm features on both channels."""
    if (
        first.shape != second.shape
        or first.shape != (len(features), 200)
        or features.shape != (len(first), 114)
        or not len(first)
    ):
        raise ValueError("Invalid lead alignment")
    if not all(np.isfinite(a).all() for a in (first, second, features)):
        raise ValueError("Nonfinite input")
    w = np.stack([patches(first), patches(second)], axis=1)
    other = qrs_features(second, features[:, :54])
    x = np.column_stack([features[:, :102], other[:, 54:102]]).astype(np.float32)
    return w, x


def reliable(first, second):
    """Abstain on flat, absent or duplicated auxiliary windows."""
    if first.shape != second.shape or first.shape != (len(first), 200):
        raise ValueError("Expected synchronized windows")
    a, b = [t[:, 42:138].astype(float) for t in (first, second)]
    span = np.ptp(b, axis=1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    corr = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    return (span > max(1e-6, 0.05 * np.median(span))) & (np.abs(corr) < 0.99999)


class Fusion(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown mode")
        self.mode = mode
        self.embed = nn.Sequential(nn.Linear(24, 16), nn.LayerNorm(16), nn.GELU())
        self.position = nn.Parameter(torch.randn(8, 16) * 0.05)
        self.qkv = nn.Linear(16, 48)
        self.project = nn.Sequential(nn.Linear(32, 16), nn.GELU())
        self.aux = nn.Sequential(nn.Linear(150, 64), nn.LayerNorm(64), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(128, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.15), nn.Linear(48, 5)
        )

    def forward(self, w, x):
        if self.mode == "mono":
            w = w[:, :1].expand(-1, 2, -1, -1)
            x = torch.cat([x[:, :102], x[:, 54:102]], 1)
        z = self.embed(w) + self.position
        q, k, v = self.qkv(z).chunk(3, -1)
        if self.mode == "cross":
            # The other channel supplies every key and value, including neighboring patches.
            attn = ((q @ k.flip(1).transpose(-1, -2)) * 0.25).softmax(-1)
            paired = attn @ v.flip(1)
        else:
            paired = v
        h = self.project(torch.cat([z, paired], -1))
        pooled = torch.cat([h.mean(2), h.amax(2)], -1).flatten(1)
        return self.head(torch.cat([pooled, self.aux(x)], 1))


def restore(state):
    model = Fusion(state["mode"])
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def score(net, w, x):
    net.eval()
    if not len(w):
        return np.empty(0, np.float32)
    return torch.cat(
        [net(a, b).softmax(1)[:, 3] for a, b in zip(w.split(1024), x.split(1024), strict=True)]
    ).numpy()


def predict(model, state, w, x):
    return score(
        model, torch.as_tensor(w), ((torch.as_tensor(x) - state["mean"]) / state["std"]).clamp(-6, 6)
    )


def balance_f(base, labels, patients):
    """Allocate the same total F sampling mass to each patient with a fusion beat."""
    result = base.copy()
    m = labels == 3
    keys, index, n = np.unique(patients[m], return_inverse=True, return_counts=True)
    if not len(keys):
        raise ValueError("No patients with F")
    result[m] = base[m].sum() / (len(keys) * n[index])
    return result


def train(w, x, y, patients, *, seed=42, mode="cross", epochs=9, equal_f=False):
    if (
        w.shape != (len(y), 2, 8, 24)
        or x.shape != (len(y), 150)
        or not np.isin(y, [0, 1, 2, 3, 5]).all()
    ):
        raise ValueError("Invalid training population")
    torch.manual_seed(seed)
    net = Fusion(mode)
    w, x = torch.as_tensor(w), torch.as_tensor(x)
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp(min=1e-4)
    x = ((x - mean) / std).clamp(-6, 6)
    labels = np.where(y == 5, 4, y)
    base = weights(labels, patients)
    if equal_f:
        base = balance_f(base, labels, patients)
    sampling = base
    normal = np.flatnonzero(labels == 0)
    target = torch.as_tensor(labels, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    history = []
    for epoch in range(epochs):
        if epoch in (3, 6):
            pool = normal[torch.randperm(len(normal), generator=gen)[:32768].numpy()]
            p = score(net, w[pool], x[pool])
            hard = pool[np.argsort(-p, kind="stable")[: max(1, len(pool) // 20)]]
            sampling = base.copy()
            sampling[normal] *= 0.5
            sampling[hard] += 0.26 * base[hard] / base[hard].sum()
        ids = torch.multinomial(torch.from_numpy(sampling), 4096, replacement=True, generator=gen)
        net.train()
        losses = []
        for j in ids.split(128):
            a = w[j] * (0.9 + 0.2 * torch.rand(len(j), 2, 1, 1)) + 0.008 * torch.randn_like(w[j])
            out = net(a, x[j])
            loss = F.cross_entropy(out, target[j], weight=torch.tensor([2.0, 1.0, 1.0, 3.0, 1.0]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return dict(model=net.state_dict(), mode=mode, seed=seed, mean=mean, std=std, history=history)
