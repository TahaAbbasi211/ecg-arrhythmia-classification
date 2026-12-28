"""Two-lead multiscale ECG transformer for the optional offline research audit."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.encoder_features import COLUMNS
from src.mst_features import TOKENS, SAMPLES

MODES = ("full", "plain", "single")
WIDTH = 24


class Transformer(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Invalid mode")
        self.single = mode == "single"
        self.project = nn.Linear(48, WIDTH)
        self.position = nn.Parameter(torch.randn(1, 12, WIDTH) * 0.05)
        self.context = nn.Linear(len(COLUMNS), WIDTH)
        self.token = nn.Parameter(torch.randn(1, 1, WIDTH) * 0.05)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    WIDTH, 3, 48, dropout=0.10, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 3)

    def forward(self, w, x):
        if self.single:
            w = w[:, :1]
        # Each token contains 24 consecutive samples from both leads.
        h = w.reshape(len(w), w.shape[1], 2, 4, 24).transpose(2, 3).reshape(len(w), -1, 48)
        h = self.project(h) + self.position[:, : h.shape[1]]
        h = torch.cat((self.token.expand(len(w), -1, -1), self.context(x)[:, None], h), dim=1)
        h = self.norm(self.blocks(h)[:, 0])
        return self.head(h), F.normalize(h, dim=1)


def supervised_contrastive(h, y, people, temperature=0.15):
    """Match the same outcome across patients. Ignore all within-patient pairs."""
    valid = people[:, None] != people
    positive = valid & (y[:, None] == y)
    use = positive.any(1)
    if not use.any():
        return h.sum() * 0
    sim = (h[use] @ h.T) / temperature
    logp = sim - torch.logsumexp(sim.masked_fill(~valid[use], -torch.inf), 1, keepdim=True)
    return -((logp * positive[use]).sum(1) / positive[use].sum(1)).mean()


def restore(state):
    model = Transformer(state["mode"])
    model.load_state_dict(
        {k: torch.as_tensor(v, dtype=torch.float32) for k, v in state["params"].items()}
    )
    return model.eval()


def normalize(x, center, scale):
    return np.clip(
        (x[:, : len(COLUMNS)] - np.asarray(center, dtype="f")) / np.asarray(scale, dtype="f"), -4, 4
    ).astype("f")


@torch.inference_mode()
def predict(w, x, models, center, scale):
    if (
        w.shape != (len(x), TOKENS, 2, SAMPLES)
        or x.ndim != 2
        or x.shape[1] < len(COLUMNS)
        or not np.isfinite(w).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid transformer features")
    if len(w) == 0:
        return np.empty((len(models), 0, 3))
    raw = torch.as_tensor(w, dtype=torch.float32)
    h = torch.from_numpy(normalize(x, center, scale))
    return np.stack(
        [
            torch.cat([m(raw[j : j + 256], h[j : j + 256])[0] for j in range(0, len(x), 256)]).numpy()
            for m in models
        ]
    )
