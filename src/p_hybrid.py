"""Small convolutional P-region encoder with optional RR and shape inputs."""

import numpy as np
import torch
from torch import nn


class Hybrid(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.wave = nn.Sequential(
            nn.Conv1d(4, 12, 7, 2, 3),
            nn.BatchNorm1d(12),
            nn.SiLU(),
            nn.Conv1d(12, 16, 5, 2, 2),
            nn.BatchNorm1d(16),
            nn.SiLU(),
            nn.Conv1d(16, 16, 3, 2, 1),
            nn.BatchNorm1d(16),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(3),
            nn.Flatten(),
        )
        self.aux = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Dropout(0.15)) if width else None
        self.out = nn.Sequential(
            nn.Linear(80 if width else 48, 24), nn.SiLU(), nn.Dropout(0.1), nn.Linear(24, 1)
        )

    def forward(self, wave, features):
        z = self.wave(wave)
        if self.aux is not None:
            z = torch.cat((z, self.aux(features)), dim=1)
        return self.out(z).flatten()


def scaling(x):
    return x.mean(0), x.std(0).clip(min=1e-4)


def sample_weights(y, subjects):
    # Temper the influence of patients with many examples of the same class.
    weights = np.zeros(len(y))
    for label, mass in [(0, 0.75), (1, 0.25)]:
        m = y == label
        if not m.any():
            raise ValueError("Missing N or S training class")
        _, inv, counts = np.unique(subjects[m], return_inverse=True, return_counts=True)
        w = 1 / np.sqrt(counts[inv])
        weights[m] = mass * w / w.sum()
    return weights


def train(wave, features, y, subjects, seed, epochs=8):
    torch.manual_seed(seed)
    mean, std = scaling(features)
    x = torch.from_numpy(np.clip((features - mean) / std, -6, 6))
    b = torch.from_numpy(wave)
    labels = torch.tensor(y, dtype=torch.float32)
    weights = torch.tensor(sample_weights(y, subjects), dtype=torch.float64)
    model = Hybrid(features.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.multinomial(weights, 16384, replacement=True)
        total = 0.0
        for ids in order.split(256):
            signal = b[ids]
            # Vary gain and polarity consistently across channels.
            gain = (0.9 + 0.2 * torch.rand(len(ids), 1, 1)) * torch.where(
                torch.rand(len(ids), 1, 1) < 0.5, -1.0, 1.0
            )
            signal = signal * gain + 0.02 * torch.randn_like(signal)
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(signal, x[ids]), labels[ids])
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        history.append(total / len(order))
    return dict(
        model=model.state_dict(),
        mean=torch.from_numpy(mean),
        std=torch.from_numpy(std),
        history=history,
        width=features.shape[1],
        seed=seed,
    )


def predict(state, wave, features):
    model = Hybrid(state["width"])
    model.load_state_dict(state["model"])
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(features), 1024):
            sl = slice(start, start + 1024)
            x = ((torch.from_numpy(features[sl]) - state["mean"]) / state["std"]).clamp(-6, 6)
            out.append(model(torch.from_numpy(wave[sl]), x).sigmoid().numpy())
    return np.concatenate(out)
