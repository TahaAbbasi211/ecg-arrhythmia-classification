"""Offline CNN and transformer for the V/F decision of the five-class research model."""

import numpy as np
import torch
from torch import nn

RADIUS = 3
COLUMNS = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    10,
    11,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    24,
    27,
    30,
    33,
    36,
    37,
    38,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    67,
    68,
    69,
    70,
    71,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    83,
    84,
    85,
]


def waveform(beats):
    """Two channels per detection. No reference labels or per-patient fits."""
    b = np.asarray(beats, dtype=np.float32)
    if b.ndim != 2 or b.shape[1] != 200 or not len(b) or not np.isfinite(b).all():
        raise ValueError("Invalid 360 Hz beat windows")
    q = b[:, 48:144].copy()
    q -= q.mean(1, keepdims=True)
    amplitude = np.ptp(q, axis=1)
    q /= np.maximum(amplitude[:, None], max(1e-6, float(np.median(amplitude)) * 0.1))
    typical = np.median(q, axis=0)
    if typical[np.argmax(abs(typical))] < 0:
        q = -q
        typical = -typical
    return np.stack((q, q - typical), axis=1)


def neighborhoods(record, radius):
    """Index into consecutive recording blocks. Padded tokens repeat the center and are masked."""
    if record.ndim != 1 or not len(record) or radius < 0:
        raise ValueError("Invalid sequence layout")
    center = np.arange(len(record))[:, None]
    index = center + np.arange(-radius, radius + 1)
    block = np.r_[0, np.cumsum(record[1:] != record[:-1])]
    mask = (index < 0) | (index >= len(record))
    mask |= block[index.clip(0, len(record) - 1)] != block[:, None]
    return np.where(mask, center, index), mask


class PairNet(nn.Module):
    def __init__(self, temporal):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 12, 7, 3, 3),
            nn.BatchNorm1d(12),
            nn.SiLU(),
            nn.Conv1d(12, 16, 5, 2, 2),
            nn.BatchNorm1d(16),
            nn.SiLU(),
            nn.Conv1d(16, 16, 3, 2, 1),
            nn.BatchNorm1d(16),
            nn.SiLU(),
            nn.AvgPool1d(2),
            nn.Flatten(),
        )
        self.project = nn.Sequential(nn.Linear(64 + len(COLUMNS), 32), nn.LayerNorm(32), nn.GELU())
        self.out = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Dropout(0.15), nn.Linear(16, 1))
        self.radius = RADIUS if temporal else 0
        if temporal:
            self.position = nn.Parameter(torch.randn(1, 2 * RADIUS + 1, 32) * 0.02)
            self.attention = nn.TransformerEncoderLayer(
                32, 4, 64, dropout=0.12, batch_first=True, activation="gelu", norm_first=True
            )

    def encode(self, wave, aux):
        return self.project(torch.cat([self.conv(wave), aux], dim=1))

    def classify(self, token, mask):
        if self.radius:
            token = self.attention(token + self.position, src_key_padding_mask=mask)
        return self.out(token[:, self.radius]).flatten()

    def forward(self, wave, aux, mask):
        b, t = mask.shape
        # Do not let padding enter convolutional batch statistics.
        valid = ~mask
        embeddings = self.encode(wave[valid], aux[valid])
        token = embeddings.new_zeros((b, t, 32))
        token[valid] = embeddings
        return self.classify(token, mask)


def sample_weights(y, subjects):
    weights = np.zeros(len(y))
    for k, mass in [(2, 0.72), (3, 0.28)]:
        m = y == k
        if not m.any():
            raise ValueError("Missing V or F")
        _, ix, n = np.unique(subjects[m], return_inverse=True, return_counts=True)
        w = n[ix] ** -0.5
        weights[m] = mass * w / w.sum()
    return weights


def train(wave, aux, rec, y, subjects, train_mask, temporal, seed, epochs=8):
    torch.manual_seed(seed)
    net = PairNet(temporal)
    selected = np.flatnonzero(train_mask & np.isin(y, [2, 3]))
    order, mask = neighborhoods(rec, net.radius)
    if not train_mask[order[selected]].all():
        raise ValueError("Cross-fold sequence")
    mean = aux[selected].mean(0)
    std = aux[selected].std(0).clip(min=1e-4)
    x = torch.from_numpy(np.clip((aux - mean) / std, -6, 6))
    wave = torch.from_numpy(wave)
    labels = torch.tensor(y == 3, dtype=torch.float32)
    weights = torch.from_numpy(sample_weights(y[selected], subjects[selected]))
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    history = []
    for epoch in range(epochs):
        net.train()
        samples = selected[torch.multinomial(weights, 6144, replacement=True, generator=rng).numpy()]
        loss_sum = 0.0
        for center in np.split(samples, 48):
            ids = order[center]
            signal = wave[ids]
            gain = 0.9 + 0.2 * torch.rand(len(center), 1, 1, 1)
            signal = signal * gain + 0.012 * torch.randn_like(signal)
            optimizer.zero_grad(set_to_none=True)
            logits = net(signal, x[ids], torch.from_numpy(mask[center]))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[center])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item()
        history.append(loss_sum / 48)
    return dict(
        model=net.state_dict(),
        temporal=temporal,
        mean=torch.from_numpy(mean),
        std=torch.from_numpy(std),
        seed=seed,
        history=history,
    )


def restore(state):
    net = PairNet(state["temporal"])
    net.load_state_dict(state["model"])
    return net.eval()


@torch.inference_mode()
def predict(net, state, wave, aux, rec, selected):
    if not len(selected):
        return np.empty(0, np.float32)
    ix, mask = neighborhoods(rec, net.radius)
    ix = ix[selected]
    mask = mask[selected]
    unique, inverse = np.unique(ix, return_inverse=True)
    tokens = []
    for start in range(0, len(unique), 2048):
        ids = unique[start : start + 2048]
        x = ((torch.from_numpy(aux[ids]) - state["mean"]) / state["std"]).clamp(-6, 6)
        tokens.append(net.encode(torch.from_numpy(wave[ids]), x))
    embeddings = torch.cat(tokens)
    ids = torch.from_numpy(inverse.reshape(ix.shape))
    invalid = torch.from_numpy(mask)
    return (
        torch.cat(
            [
                net.classify(embeddings[k], m)
                for k, m in zip(ids.split(1024), invalid.split(1024), strict=True)
            ]
        )
        .sigmoid()
        .numpy()
    )
