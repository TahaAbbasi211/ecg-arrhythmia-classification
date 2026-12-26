"""Offline V/F contrastive encoder. Learn across patients, adapt within a recording."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.vf_sequence import COLUMNS, sample_weights

# Include compensatory timing and morphology of nearby beats.
FIELDS = COLUMNS + [51, 52, 53] + list(range(86, 102))


def descriptors(features):
    """One unlabeled recording or block. Return original and robust local descriptors."""
    x = np.asarray(features, np.float32)
    if x.ndim != 2 or x.shape[1] != 114 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid QRS context")
    x = x[:, FIELDS]
    lo, center, hi = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
    # Bound effect of quantization and near-constant channels.
    scale = np.maximum((hi - lo) / 1.349, 0.05 * np.abs(center) + 1e-4)
    z = np.arcsinh((x - center) / scale).clip(-5, 5)
    return np.column_stack((x, z)).astype(np.float32)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 12, 9, 3, 4),
            nn.BatchNorm1d(12),
            nn.SiLU(),
            nn.Conv1d(12, 16, 5, 2, 2),
            nn.BatchNorm1d(16),
            nn.SiLU(),
            nn.AvgPool1d(4),
            nn.Flatten(),
        )
        self.encoder = nn.Sequential(
            nn.Linear(64 + 2 * len(FIELDS), 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 24),
        )
        self.head = nn.Linear(24, 1)

    def forward(self, w, x):
        z = self.encoder(torch.cat([self.cnn(w), x], dim=1))
        return self.head(z).flatten(), F.normalize(z, dim=1)


def contrastive(z, y, patient, temperature=0.15):
    """Attract same-class examples from different patients, repel all other-class examples."""
    same = y[:, None] == y[None, :]
    positive = same & (patient[:, None] != patient[None, :])
    usable = positive.any(1)
    if not usable.any():
        return z.sum() * 0
    logits = (z @ z.T) / temperature
    log_denom = logits.masked_fill(same & ~positive, -torch.inf)[usable].logsumexp(1)
    avg = (logits * positive).sum(1)[usable] / positive.sum(1)[usable]
    return (log_denom - avg).mean()


def mine(y, weights, prob):
    """Put half of V sampling mass on the top decile of V by learned F score."""
    pool = np.flatnonzero(y == 2)
    if not len(pool) or prob.shape != pool.shape or not np.isfinite(prob).all():
        raise ValueError("Invalid mining pool")
    hard = pool[np.argsort(-prob, kind="stable")[: max(1, len(pool) // 10)]]
    result = weights.copy()
    result[pool] *= 0.5
    result[hard] += 0.5 * weights[pool].sum() * weights[hard] / weights[hard].sum()
    return result, hard


def scale(x, state):
    t = ((torch.as_tensor(x) - state["mean"]) / state["std"]).clamp(-6, 6)
    if not state["adaptive"]:
        t[:, len(FIELDS) :] = 0
    return t


@torch.inference_mode()
def score(net, w, x):
    net.eval()
    if not len(w):
        return np.empty(0, np.float32)
    return torch.cat(
        [net(a, b)[0].sigmoid() for a, b in zip(w.split(1024), x.split(1024), strict=True)]
    ).numpy()


def restore(state):
    net = Encoder()
    net.load_state_dict(state["model"])
    return net.eval()


def predict(net, state, w, x):
    return score(net, torch.as_tensor(w), scale(x, state))


def train(w, x, y, patient, *, seed=42, adaptive=True, contrast=True, mining=True, epochs=10):
    if not np.isin(y, [2, 3]).all() or len({len(a) for a in (w, x, y, patient)}) != 1:
        raise ValueError("Only aligned training pairs are allowed")
    torch.manual_seed(seed)
    net = Encoder()
    state = dict(
        mean=torch.tensor(x.mean(0)),
        std=torch.tensor(x.std(0).clip(min=1e-4)),
        adaptive=adaptive,
        seed=seed,
        contrast=contrast,
        mining=mining,
    )
    x = scale(x, state)
    w = torch.tensor(w)
    labels = torch.tensor(y == 3, dtype=torch.float32)
    subjects = torch.tensor(np.unique(patient, return_inverse=True)[1])
    base = sample_weights(y, patient)
    weights = base
    v = np.flatnonzero(y == 2)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    history = []
    for epoch in range(epochs):
        row = {}
        if mining and epoch in (2, 5, 8):
            prob = score(net, w[v], x[v])
            weights, hard = mine(y, base, prob)
            row.update(
                hard=len(hard),
                subjects=len(np.unique(patient[hard])),
                threshold=float(prob[np.isin(v, hard)].min()),
            )
        samples = torch.multinomial(torch.from_numpy(weights), 4096, replacement=True, generator=rng)
        net.train()
        losses = []
        for ids in samples.split(128):
            a = w[ids] * (0.9 + 0.2 * torch.rand(len(ids), 1, 1)) + 0.012 * torch.randn_like(w[ids])
            opt.zero_grad(set_to_none=True)
            logits, z = net(a, x[ids])
            bce = F.binary_cross_entropy_with_logits(logits, labels[ids])
            reg = contrastive(z, labels[ids], subjects[ids]) if contrast else z.new_zeros(())
            loss = bce + 0.12 * reg
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append([bce.item(), reg.item()])
        row["bce"], row["contrastive"] = np.mean(losses, axis=0).tolist()
        history.append(row)
    state.update(model=net.state_dict(), history=history)
    return state
