"""Offline CNNs. Sequence edges repeat the nearest beat of the same recording."""

import torch
from torch import nn
import numpy as np


def sequences(g, context):
    centers = np.arange(len(g))
    seq = centers[:, None] + np.arange(-context, context + 1)
    for k in np.unique(g):
        idx = centers[g == k]
        if len(idx) != idx[-1] - idx[0] + 1:
            raise ValueError("Recordings must be contiguous")
        seq[idx] = seq[idx].clip(idx[0], idx[-1])
    return torch.as_tensor(seq, dtype=torch.long)


class BeatNet(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.family = family
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 12, 9, 3, padding=4),
            nn.BatchNorm1d(12),
            nn.SiLU(),
            nn.Conv1d(12, 24, 7, 3, padding=3),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.Conv1d(24, 32, 5, 2, padding=2),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        if family == "temporal":
            self.rnn = nn.LSTM(32, 16, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(34 if family == "hybrid" else 32, 3))

    def forward(self, x, rr):
        b, t, n = x.shape
        z = self.encoder(x.reshape(-1, 1, n)).reshape(b, t, 32)
        if self.family == "temporal":
            z = self.rnn(z)[0]
        z = z[:, t // 2]
        if self.family == "hybrid":
            z = torch.cat((z, rr), dim=1)
        return self.head(z)


def loss(logits, labels, weight, method):
    ce = nn.functional.cross_entropy(logits, labels, reduction="none")
    if method == "focal":
        return ((1 - torch.exp(-ce)) ** 2 * ce).mean()
    if method == "weighted":
        return (weight[labels] * ce).mean()
    return ce.mean()
